globalThis.changeFontSize = (() => {
    const min = 80;
    const max = 140;
    let percent = 100;

    return button => {
        const next = Math.min(max, Math.max(min, percent + Number(button.dataset.fontStep)));
        if (next === percent) return;

        percent = next;
        document.documentElement.style.fontSize = `${percent}%`;
        for (const control of button.parentElement.querySelectorAll("[data-font-step]")) {
            const atLimit = Number(control.dataset.fontStep) < 0 ? percent === min : percent === max;
            control.setAttribute("aria-disabled", String(atLimit));
        }
    };
})();
