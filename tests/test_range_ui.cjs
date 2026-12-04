// DOM-contract tests for the actual bridge script; no browser or Forge process.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const code = fs.readFileSync(path.join(__dirname, '../javascript/krea_noise_range.js'), 'utf8');

class Element extends EventTarget {
    constructor(value = '') {
        super();
        this.value = value;
        this.dataset = {};
        this.attributes = {};
        this.style = {setProperty(name, value) {this[name] = value;}};
        this.classes = new Set();
        this.classList = {toggle: (name, on) => on ? this.classes.add(name) : this.classes.delete(name)};
        this.textContent = '';
        this.children = new Map();
    }
    querySelector(selector) {return this.children.get(selector) || null;}
    setAttribute(name, value) {this.attributes[name] = value;}
}

function fixture(initial = {}) {
    const root = new Element();
    const host = new Element();
    const field = new Element(initial.value || '');
    const state = new Element();
    state.dataset = {start: '0', stop: '25', value: '', error: '', ...initial};
    const handles = [new Element('0'), new Element('25')];
    const readouts = [new Element('0'), new Element('25')];
    const error = new Element();
    const hooks = [];
    const events = [];
    ['start', 'stop'].forEach((key, i) => {
        host.children.set(`[data-range-handle="${key}"]`, handles[i]);
        host.children.set(`[data-range-readout="${key}"]`, readouts[i]);
    });
    host.children.set('.krea-range-error', error);
    root.children.set('[data-krea-noise-range]', host);
    root.children.set('#krea_sve_txt2img_noise_range textarea, #krea_sve_txt2img_noise_range input', field);
    root.children.set('[data-krea-noise-state]', state);
    field.addEventListener('input', event => events.push({value: field.value, bubbles: event.bubbles}));
    const context = vm.createContext({document: root, gradioApp: () => root,
        onUiLoaded: fn => hooks.push(fn), onUiUpdate: fn => hooks.push(fn), Event, AbortController});
    vm.runInContext(code, context);
    return {root, host, field, state, handles, readouts, error, events,
        update: () => hooks.forEach(fn => fn()),
        edit(index, value) {
            const element = handles[index];
            element.value = value;
            element.dispatchEvent(new Event('input'));
        }};
}

test('startup displays migrated range without overwriting the saved value', () => {
    const f = fixture({start: '65', stop: '100'});
    assert.deepEqual(f.readouts.map(e => e.textContent), ['65%', '100%']);
    assert.equal(f.field.value, '');
    assert.equal(f.events.length, 0);
});

test('both handles write one atomic paired value through a bubbling Gradio input event', () => {
    const f = fixture();
    f.edit(0, '20');
    f.edit(1, '60');
    assert.deepEqual(f.events, [{value: '20:25', bubbles: true}, {value: '20:60', bubbles: true}]);
    assert.deepEqual(f.readouts.map(e => e.textContent), ['20%', '60%']);
    assert.equal(f.host.style['--krea-start'], '20%');
    assert.equal(f.host.style['--krea-stop'], '60%');
});

test('Crossing handles keep a valid range without moving the other end', () => {
    const f = fixture();
    f.edit(0, '80');
    assert.equal(f.field.value, '24:25');
    f.edit(1, '-5');
    assert.equal(f.field.value, '24:25');
    f.edit(1, '200');
    assert.equal(f.field.value, '24:100');
    f.edit(0, '-10');
    assert.equal(f.field.value, '0:100');
});

test('late server replies cannot overwrite a newer drag', () => {
    const f = fixture();
    f.edit(0, '20');
    f.edit(1, '60');
    f.update(); // Server state is still the previous empty legacy value.
    assert.deepEqual(f.readouts.map(e => e.textContent), ['20%', '60%']);
    Object.assign(f.state.dataset, {start: '20', stop: '25', value: '20:25'});
    f.update();
    assert.deepEqual(f.readouts.map(e => e.textContent), ['20%', '60%']);
});

test('reset to identical initial server state refreshes handles after an edit', () => {
    const f = fixture();
    f.edit(0, '20');
    f.field.value = ''; // Programmatic reset, no input event.
    f.update();
    assert.deepEqual(f.readouts.map(e => e.textContent), ['0%', '25%']);
    assert.equal(f.events.length, 1);
});

test('PNG restoration and preset updates refresh controls without emitting edits', () => {
    const f = fixture();
    f.field.value = '20.125:60.75';
    Object.assign(f.state.dataset, {start: '20.125', stop: '60.75', value: f.field.value});
    f.update();
    assert.deepEqual(f.readouts.map(e => e.textContent), ['20.125%', '60.75%']);
    f.field.value = '';
    Object.assign(f.state.dataset, {start: '0', stop: '100', value: ''});
    f.update();
    assert.deepEqual(f.readouts.map(e => e.textContent), ['0%', '100%']);
    assert.equal(f.events.length, 0);
});

test('repeated Forge UI updates do not accumulate event handlers', () => {
    const f = fixture();
    for (let i = 0; i < 10; i++) f.update();
    f.edit(1, '70');
    assert.equal(f.events.length, 1);
    f.handles[0].dispatchEvent(new Event('focus'));
    assert.equal(f.handles[0].style.zIndex, '3');
    assert.equal(f.handles[1].style.zIndex, '2');
});

test('server validation errors are exposed without replacing the saved data', () => {
    const f = fixture({value: '60:20', error: 'Noise range must satisfy Start < Stop'});
    assert.match(f.error.textContent, /Start < Stop/);
    assert.equal(f.field.value, '60:20');
    assert.equal(f.events.length, 0);
    f.edit(1, '80');
    assert.equal(f.error.textContent, '');
    assert.equal(f.field.value, '0:80');
});

test('keyboard arrows, page keys and home/end move the focused handle and prevent crossing', () => {
    const f = fixture();
    const key = (index, name) => {
        const event = new Event('keydown', {cancelable: true});
        Object.defineProperty(event, 'key', {value: name});
        f.handles[index].dispatchEvent(event);
        assert.equal(event.defaultPrevented, true);
    };
    key(0, 'ArrowRight');
    assert.equal(f.field.value, '1:25');
    key(1, 'PageUp');
    assert.equal(f.field.value, '1:35');
    key(1, 'End');
    assert.equal(f.field.value, '1:100');
    key(0, 'Home');
    assert.equal(f.field.value, '0:100');
    key(0, 'End');
    assert.equal(f.field.value, '99:100');
});
