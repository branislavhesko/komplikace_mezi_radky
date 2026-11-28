globalThis.timelinePan = (() => {
    const drags = new WeakMap();
    const draggedClicks = new WeakSet();

    function startDrag(event) {
        if (event.button !== 0) return;

        const scroller = event.currentTarget;
        draggedClicks.delete(scroller);
        if (event.pointerType !== "mouse" || scroller.scrollWidth <= scroller.clientWidth) return;

        drags.set(scroller, {
            pointerId: event.pointerId,
            startX: event.clientX,
            startScroll: scroller.scrollLeft,
            dragging: false,
        });
    }

    function stopDrag(event) {
        const scroller = event.currentTarget;
        const drag = drags.get(scroller);
        if (drag?.pointerId !== event.pointerId) return;

        if (drag.dragging) {
            scroller.classList.remove("timeline-dragging");
            draggedClicks.add(scroller);
        }
        drags.delete(scroller);
    }

    function moveDrag(event) {
        const scroller = event.currentTarget;
        const drag = drags.get(scroller);
        if (drag?.pointerId !== event.pointerId) return;
        if (!(event.buttons & 1)) {
            stopDrag(event);
            return;
        }

        const delta = event.clientX - drag.startX;
        if (!drag.dragging) {
            if (Math.abs(delta) < 5) return;
            drag.dragging = true;
            scroller.setPointerCapture(event.pointerId);
            scroller.classList.add("timeline-dragging");
        }
        event.preventDefault();
        scroller.scrollLeft = drag.startScroll - delta;
    }

    function scrollByWheel(event) {
        if (event.ctrlKey || event.metaKey || !event.cancelable) return;

        const scroller = event.currentTarget;
        const mode = event.deltaMode;
        const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
        const scale = mode === 1 ? 16 : mode === 2 ? scroller.clientWidth : 1;
        const previous = scroller.scrollLeft;
        scroller.scrollLeft += delta * scale;
        if (scroller.scrollLeft !== previous) event.preventDefault();
    }

    function suppressDragClick(event) {
        if (event.detail === 0 || !draggedClicks.delete(event.currentTarget)) return;
        event.preventDefault();
        event.stopPropagation();
    }

    return {
        pointerdown: startDrag,
        pointermove: moveDrag,
        pointerup: stopDrag,
        pointercancel: stopDrag,
        lostpointercapture(event) {
            if (event.target === event.currentTarget) stopDrag(event);
        },
        wheel: scrollByWheel,
        click: suppressDragClick,
    };
})();
