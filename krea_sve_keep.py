"""Map positive-prompt <keep> spans to the rows of Krea's own conditioning."""
from functools import lru_cache
import re


TAGS = re.compile(r"</?keep>")


def split_markup(marked):
    """Remove only the delimiters; record offsets in the unchanged text."""
    parts, spans = [], []
    cursor = length = depth = 0
    for tag in TAGS.finditer(marked):
        parts.append(marked[cursor:tag.start()])
        length += tag.start() - cursor
        if tag.group() == "<keep>":
            if not depth:
                start = length
            depth += 1
        else:
            if not depth:
                raise ValueError("Unmatched </keep> in the positive prompt")
            depth -= 1
            if not depth and start < length:
                spans.append((start, length))
        cursor = tag.end()
    if depth:
        raise ValueError("Missing </keep> in the positive prompt")
    parts.append(marked[cursor:])
    return "".join(parts), tuple(spans)


def branch_schedules(marked, steps):
    """Keep per-occurrence spans through Forge's AND branches, weights and schedules."""
    from modules import prompt_parser

    clean, spans = split_markup(marked)
    start = 0
    branches = []
    separators = list(prompt_parser.re_AND.finditer(clean))
    for stop, following in [(m.start(), m.end()) for m in separators] + [(len(clean), len(clean))]:
        branch = prompt_parser.re_weight.fullmatch(clean[start:stop]).group(1)
        # Re-open a range on either side of AND. Keep branch weight syntax out
        # of the tagged text, just as Forge keeps it out of the encoder.
        tagged = branch
        for left, right in reversed(spans):
            a, b = max(0, left - start), min(len(branch), right - start)
            if a < b:
                tagged = tagged[:a] + "<keep>" + tagged[a:b] + "</keep>" + tagged[b:]
        plain_steps, tagged_steps = prompt_parser.get_learned_conditioning_prompt_schedules([branch, tagged], steps)
        mapped = []
        if len(plain_steps) != len(tagged_steps):
            raise ValueError("Keep tags changed a prompt schedule; wrap the phrase inside the schedule instead")
        for (end, plain), (tagged_end, rendered) in zip(plain_steps, tagged_steps):
            text, ranges = split_markup(rendered)
            if end != tagged_end or text != plain:
                raise ValueError("Could not align keep tags with the scheduled prompt")
            mapped.append((end, text, ranges))
        branches.append(mapped)
        start = following
    return branches


@lru_cache(maxsize=1)
def offset_tokenizer(tokenizer):
    # Forge normally loads the slow Qwen tokenizer. Build its offset-capable
    # equivalent from the loaded vocabulary, without downloading any files.
    if tokenizer.is_fast:
        return tokenizer.backend_tokenizer
    from transformers.convert_slow_tokenizer import convert_slow_tokenizer
    fast = convert_slow_tokenizer(tokenizer)
    fast.add_tokens([token for _, token in sorted(tokenizer.added_tokens_decoder.items())])
    return fast


def token_rows(engine, text, spans, row_count):
    if not spans:
        return ()
    # The Krea engine strips the user text; Forge's SDTokenizer unescapes
    # literal parentheses even with emphasis disabled. Preserve those offsets.
    def unescape(value):
        return value.replace(r"\(", "(").replace(r"\)", ")")

    leading = len(text) - len(text.lstrip())
    body = text.strip()
    head, tail = engine.llama_template.split("{}")
    intervals = []
    for start, end in spans:
        a = max(0, start - leading)
        b = min(len(body), end - leading)
        if a < b:
            intervals.append((len(head) + len(unescape(body[:a])), len(head) + len(unescape(body[:b]))))
    if not intervals:
        return ()
    encoded = offset_tokenizer(engine.tokenizer.tokenizer).encode(head + unescape(body) + tail)
    # Verify every token against the real Forge path. Never guess from word
    # counts or tokenize the marked phrase in isolation (BPE boundaries move).
    actual = engine._tokenize_with_weights(text, [])[0]
    if encoded.ids != [token for token, _ in actual]:
        raise ValueError("Could not align keep tags with the active Krea tokenizer")
    # Krea removes the system prefix, not the suffix. Optional image reference
    # rows precede the user text, so count back from the unchanged template end.
    shift = row_count - len(actual)
    rows = tuple(i + shift for i, (a, b) in enumerate(encoded.offsets)
                 if any(a < end and start < b for start, end in intervals))
    if not rows or rows[0] < 0:
        raise ValueError("Could not align protected tokens with Krea conditioning")
    return rows


def batch_rows(engine, marked_prompts, clean_prompts, branches_by_image, steps):
    if (len(marked_prompts) != len(branches_by_image) or
            [TAGS.sub("", prompt) for prompt in marked_prompts] != list(clean_prompts)):
        raise ValueError("The batch prompts changed after keep tags were read; protection cannot be aligned")
    result, cache = {}, {}
    for image, (marked, branches) in enumerate(zip(marked_prompts, branches_by_image)):
        if not TAGS.search(marked):
            continue
        mapped = branch_schedules(marked, steps)
        if len(mapped) != len(branches):
            raise ValueError("Keep tags do not match the encoded prompt branches")
        for branch_index, (versions, branch) in enumerate(zip(mapped, branches)):
            if [v[0] for v in versions] != [entry.end_at_step for entry in branch.schedules]:
                raise ValueError("Keep tags do not match the encoded prompt schedule")
            for index, ((_, text, spans), entry) in enumerate(zip(versions, branch.schedules)):
                if spans:
                    key = (text, spans, entry.cond.shape[0])
                    if key not in cache:
                        cache[key] = token_rows(engine, *key)
                    result[image, branch_index, index] = cache[key]
    return result
