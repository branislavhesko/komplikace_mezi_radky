globalThis.documentHighlights = {
    handle(event, emit) {
        const mark = event.target.closest("mark[data-span-start][data-span-end]");
        if (event.type === "contextmenu") {
            if (this.addSelection(event, emit) || !mark) return;
            this.confirmRemoval(event, emit, mark, event.clientX, event.clientY);
        } else if (mark && ["Enter", " "].includes(event.key)) {
            const {left, bottom} = mark.getBoundingClientRect();
            this.confirmRemoval(event, emit, mark, left, bottom);
        }
    },

    addSelection(event, emit) {
        const root = event.currentTarget;
        const selection = window.getSelection();
        if (!selection?.rangeCount || selection.isCollapsed) return false;

        const range = selection.getRangeAt(0);
        if (!root.contains(range.startContainer) || !root.contains(range.endContainer) || !range.toString().trim()) {
            return false;
        }
        const {clientX, clientY} = event;
        const onSelection = Array.from(range.getClientRects()).some(
            ({left, right, top, bottom}) => left <= clientX && clientX <= right && top <= clientY && clientY <= bottom,
        );
        if (!onSelection) return false;

        const prefix = document.createRange();
        prefix.selectNodeContents(root);
        prefix.setEnd(range.startContainer, range.startOffset);
        // HTML range offsets use UTF-16; the server uses Unicode code point offsets.
        const start = Array.from(prefix.toString()).length;
        prefix.setEnd(range.endContainer, range.endOffset);
        const end = Array.from(prefix.toString()).length;

        event.preventDefault();
        selection.removeAllRanges();
        emit({start, end, operation: "add"});
        return true;
    },

    confirmRemoval(event, emit, mark, x, y) {
        event.preventDefault();

        const menu = document.createElement("div");
        menu.className = "document-highlight-menu";
        menu.setAttribute("popover", "auto");
        menu.setAttribute("role", "dialog");
        menu.setAttribute("aria-label", "Odebrat zvýraznění");

        const remove = document.createElement("button");
        remove.type = "button";
        remove.textContent = "Odebrat";
        remove.addEventListener("click", () => {
            menu.hidePopover();
            if (mark.isConnected) {
                emit({start: Number(mark.dataset.spanStart), end: Number(mark.dataset.spanEnd), operation: "remove"});
            }
        });

        const cancel = document.createElement("button");
        cancel.type = "button";
        cancel.textContent = "Zrušit";
        cancel.autofocus = true;
        cancel.addEventListener("click", () => menu.hidePopover());

        menu.append(remove, cancel);
        menu.addEventListener("toggle", ({newState}) => {
            if (newState === "closed") menu.remove();
        });
        document.body.append(menu);
        menu.showPopover();

        const margin = 8;
        const {clientWidth, clientHeight} = document.documentElement;
        menu.style.left = `${Math.max(margin, Math.min(x, clientWidth - menu.offsetWidth - margin))}px`;
        menu.style.top = `${Math.max(margin, Math.min(y, clientHeight - menu.offsetHeight - margin))}px`;
    },
};
