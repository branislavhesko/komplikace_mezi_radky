globalThis.timelinePan = (() => {
    const drags = new WeakMap();
    const draggedClicks = new WeakSet();
    const zoomDrags = new WeakMap();
    let viewportObserver;
    const zoomWidthProperty = "--timeline-zoom-width";
    const dragThreshold = 5;
    const maxTrackWidth = 1_000_000;

    function trackPosition(scroller, clientX) {
        const offset = clientX - scroller.getBoundingClientRect().left;
        return scroller.scrollLeft + Math.max(0, Math.min(scroller.clientWidth, offset));
    }

    function startDrag(event) {
        const scroller = event.currentTarget;
        if (event.button === 2 && event.pointerType === "mouse" && scroller.dataset.timelineZoomable === "true") {
            const track = scroller.querySelector(".timeline-track");
            const band = track?.querySelector(".timeline-zoom-band");
            if (!band) return;

            zoomDrags.set(scroller, {
                pointerId: event.pointerId,
                startX: event.clientX,
                start: trackPosition(scroller, event.clientX),
                track,
                band,
                dragging: false,
            });
            event.preventDefault();
            scroller.setPointerCapture(event.pointerId);
            return;
        }

        if (event.button !== 0) return;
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
        const zoom = zoomDrags.get(scroller);
        if (zoom?.pointerId === event.pointerId) {
            zoomDrags.delete(scroller);
            zoom.band.style.display = "none";
            if (event.type !== "pointerup") return;

            if (zoom.dragging || Math.abs(event.clientX - zoom.startX) >= dragThreshold) {
                zoomToSelection(scroller, zoom, trackPosition(scroller, event.clientX));
            }
            return;
        }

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
        const zoom = zoomDrags.get(scroller);
        if (zoom?.pointerId === event.pointerId) {
            if (!(event.buttons & 2)) {
                stopDrag(event);
                return;
            }
            if (!zoom.dragging && Math.abs(event.clientX - zoom.startX) < dragThreshold) return;
            zoom.dragging = true;
            const end = trackPosition(scroller, event.clientX);
            zoom.band.style.left = `${Math.min(zoom.start, end)}px`;
            zoom.band.style.width = `${Math.abs(end - zoom.start)}px`;
            zoom.band.style.display = "block";
            event.preventDefault();
            return;
        }

        const drag = drags.get(scroller);
        if (drag?.pointerId !== event.pointerId) return;
        if (!(event.buttons & 1)) {
            stopDrag(event);
            return;
        }

        const delta = event.clientX - drag.startX;
        if (!drag.dragging) {
            if (Math.abs(delta) < dragThreshold) return;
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

    function refreshVisibility(scroller) {
        const track = scroller?.querySelector(".timeline-track");
        if (!track) return;

        const width = track.getBoundingClientRect().width;
        const maxScroll = Math.max(0, width - scroller.clientWidth);
        if (scroller.scrollLeft > maxScroll) scroller.scrollLeft = maxScroll;
        const left = scroller.scrollLeft;
        const right = left + scroller.clientWidth;
        for (const element of track.querySelectorAll("[data-timeline-x]")) {
            const x = Number(element.dataset.timelineX) * width;
            element.toggleAttribute("data-timeline-hidden", x < left || x > right);
        }
    }

    function revealPoint(scroller, point = null) {
        if (!scroller?.clientWidth) return;
        const track = scroller.querySelector(".timeline-track");
        point ??= track?.querySelector('.timeline-point[aria-pressed="true"]');
        if (!track || !point) return;

        const viewport = scroller.clientWidth;
        const width = track.getBoundingClientRect().width;
        if (width <= viewport) return;
        const center = Number(point.dataset.timelineX) * width;
        if (!Number.isFinite(center)) return;

        const halfWidth = Math.min(point.offsetWidth, viewport) / 2;
        const left = Math.max(0, center - halfWidth);
        const right = Math.min(width, center + halfWidth);
        if (left >= scroller.scrollLeft && right <= scroller.scrollLeft + viewport) return;

        scroller.scrollLeft = Math.max(0, Math.min(width - viewport, center - viewport / 2));
        refreshVisibility(scroller);
    }

    function reportViewport(scroller) {
        const rem = Number.parseFloat(getComputedStyle(document.documentElement).fontSize);
        const zoomWidth = Number.parseFloat(scroller.style.getPropertyValue(zoomWidthProperty)) || 0;
        scroller.dispatchEvent(new CustomEvent("resize", {
            detail: {widthRem: scroller.clientWidth / rem, zoomWidthRem: zoomWidth / rem},
        }));
    }

    function zoomToSelection(scroller, zoom, end) {
        const span = Math.abs(end - zoom.start);
        if (span < dragThreshold) return;
        const oldWidth = zoom.track.getBoundingClientRect().width;
        const center = (zoom.start + end) / (2 * oldWidth);
        const width = Math.min(oldWidth * scroller.clientWidth / span, maxTrackWidth);
        if (width <= oldWidth) return;
        scroller.style.setProperty(zoomWidthProperty, `${width}px`);
        scroller.scrollLeft = center * zoom.track.getBoundingClientRect().width - scroller.clientWidth / 2;
        refreshVisibility(scroller);
        reportViewport(scroller);
    }

    function resetZoom(scroller) {
        const track = scroller?.querySelector(".timeline-track");
        if (!track || !scroller.style.getPropertyValue(zoomWidthProperty)) return;
        const center = (scroller.scrollLeft + scroller.clientWidth / 2) / track.getBoundingClientRect().width;
        scroller.style.removeProperty(zoomWidthProperty);
        scroller.scrollLeft = center * track.getBoundingClientRect().width - scroller.clientWidth / 2;
        refreshVisibility(scroller);
        reportViewport(scroller);
    }

    function observeViewport(scroller, initialPoint = null) {
        viewportObserver?.disconnect();
        if (!scroller) return;

        let previousWidth = 0;
        viewportObserver = new ResizeObserver((_, observer) => {
            if (!scroller.isConnected) {
                observer.disconnect();
                return;
            }
            const width = scroller.clientWidth;
            if (width > 0 && width !== previousWidth) {
                revealPoint(scroller, initialPoint);
                initialPoint = null;
            }
            previousWidth = width;
            reportViewport(scroller);
            refreshVisibility(scroller);
        });
        viewportObserver.observe(scroller);
    }

    return {
        observeViewport,
        refreshVisibility,
        revealPoint,
        resetZoom,
        pointerdown: startDrag,
        pointermove: moveDrag,
        pointerup: stopDrag,
        pointercancel: stopDrag,
        lostpointercapture(event) {
            if (event.target === event.currentTarget) stopDrag(event);
        },
        wheel: scrollByWheel,
        click: suppressDragClick,
        contextmenu(event) {
            // Keep the native menu from interrupting right-button zoom.
            if (event.isTrusted && event.button === 2 && !["touch", "pen"].includes(event.pointerType)
                && event.currentTarget.dataset.timelineZoomable === "true") {
                event.preventDefault();
                event.stopPropagation();
            }
        },
    };
})();
