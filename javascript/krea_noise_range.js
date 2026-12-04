/* Two native, keyboard-accessible handles; one atomic Gradio value for replay/queues. */
(() => {
    "use strict";

    function install() {
        const root = typeof gradioApp === "function" ? gradioApp() : document;
        const host = root.querySelector("[data-krea-noise-range]");
        const field = root.querySelector("#krea_sve_txt2img_noise_range textarea, #krea_sve_txt2img_noise_range input");
        const state = root.querySelector("[data-krea-noise-state]");
        if (!host || !field || !state) return;

        if (!host.kreaRange || host.kreaRange.field !== field) {
            if (host.kreaRange) host.kreaRange.abort.abort();
            const abort = new AbortController();
            const handles = ["start", "stop"].map(key => host.querySelector(`[data-range-handle="${key}"]`));
            const readouts = ["start", "stop"].map(key => host.querySelector(`[data-range-readout="${key}"]`));
            const error = host.querySelector(".krea-range-error");
            if (handles.some(x => !x) || readouts.some(x => !x) || !error) return;
            const ui = {field, abort, pair: [0, 25], signature: null};
            host.kreaRange = ui;

            ui.paint = (pair, message = "") => {
                ui.pair = pair;
                host.style.setProperty("--krea-start", `${pair[0]}%`);
                host.style.setProperty("--krea-stop", `${pair[1]}%`);
                handles.forEach((handle, i) => {
                    handle.value = String(pair[i]);
                    handle.setAttribute("aria-valuetext", `${pair[i]} percent`);
                    handle.setAttribute(i ? "aria-valuemin" : "aria-valuemax", String(pair[1 - i]));
                    const text = `${pair[i]}%`;
                    if (readouts[i].textContent !== text) readouts[i].textContent = text;
                });
                error.textContent = message;
                host.classList.toggle("krea-range-invalid", Boolean(message));
            };

            const commit = (index, raw) => {
                const value = Number(raw);
                if (String(raw).trim() === "" || !Number.isFinite(value)) {
                    ui.paint(ui.pair);
                    return;
                }
                const pair = [...ui.pair];
                pair[index] = Math.min(100, Math.max(0, value));
                // Handles cannot cross. Preserve the other endpoint.
                if (pair[0] >= pair[1]) {
                    pair[index] = index ? Math.min(100, pair[0] + 1) : Math.max(0, pair[1] - 1);
                }
                ui.paint(pair);
                ui.signature = null;
                const encoded = pair.join(":");
                if (field.value !== encoded) {
                    field.value = encoded;
                    // Forge uses this same native event to update Gradio's store.
                    field.dispatchEvent(new Event("input", {bubbles: true}));
                }
            };
            handles.forEach((handle, index) => {
                // Snap dragging to 1%; restored fractional ranges remain exact.
                handle.addEventListener("input", () => commit(index, Math.round(Number(handle.value))), {signal: abort.signal});
                handle.addEventListener("keydown", event => {
                    const deltas = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10};
                    let value;
                    if (event.key in deltas) value = ui.pair[index] + deltas[event.key];
                    else if (event.key === "Home") value = 0;
                    else if (event.key === "End") value = 100;
                    else return;
                    event.preventDefault();
                    commit(index, value);
                }, {signal: abort.signal});
                handle.addEventListener("focus", () => {
                    handles.forEach((h, i) => h.style.zIndex = i === index ? "3" : "2");
                }, {signal: abort.signal});
            });
        }

        const ui = host.kreaRange;
        const data = state.dataset;
        // Ignore an older callback response while a newer edit/PNG/mode value is current.
        if ((data.value || "") !== field.value) return;
        const signature = [data.start, data.stop, data.value, data.error].join("|");
        if (signature === ui.signature) return;
        const pair = [Number(data.start), Number(data.stop)];
        if (!pair.every(Number.isFinite) || pair[0] < 0 || pair[1] > 100 || pair[0] >= pair[1]) return;
        ui.signature = signature;
        ui.paint(pair, data.error || "");
    }

    if (typeof onUiLoaded === "function") onUiLoaded(install);
    if (typeof onUiUpdate === "function") {
        onUiUpdate(install);
    } else {
        // Supports isolated Gradio previews without the Forge page hooks.
        const observer = new MutationObserver(install);
        observer.observe(document.documentElement, {childList: true, subtree: true});
    }
    install();
})();
