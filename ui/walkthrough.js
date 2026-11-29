globalThis.walkthroughOverlay = (() => {
    let activeSelector = null;
    let activePlacement = "bottom";
    let activeClickSelector = null;
    let activeClickLabel = "Klikněte zde";
    let activeAltSelector = null;
    let activeAltLabel = "Nebo volitelně";
    let rafId = 0;
    let parts = null;
    let revealPending = false;
    const popoverGap = 14;
    const viewportMargin = 16;

    function ensureParts() {
        if (parts) return parts;
        const root = document.createElement("div");
        root.id = "wt-overlay-root";
        root.className = "wt-overlay-root";
        root.style.display = "none";

        const makeMask = (name) => {
            const el = document.createElement("div");
            el.className = `wt-mask wt-mask--${name}`;
            const block = (event) => {
                event.preventDefault();
                event.stopPropagation();
            };
            for (const type of ["click", "mousedown", "pointerdown", "contextmenu"]) {
                el.addEventListener(type, block, true);
            }
            root.appendChild(el);
            return el;
        };

        const masks = {
            top: makeMask("top"),
            bottom: makeMask("bottom"),
            left: makeMask("left"),
            right: makeMask("right"),
        };

        const ring = document.createElement("div");
        ring.className = "wt-spotlight-ring";
        root.appendChild(ring);

        const clickRing = document.createElement("div");
        clickRing.className = "wt-click-ring";
        clickRing.style.display = "none";
        root.appendChild(clickRing);

        const clickPill = document.createElement("div");
        clickPill.className = "wt-click-pill";
        clickPill.style.display = "none";
        root.appendChild(clickPill);

        const altRing = document.createElement("div");
        altRing.className = "wt-alt-ring";
        altRing.style.display = "none";
        root.appendChild(altRing);

        const altPill = document.createElement("div");
        altPill.className = "wt-alt-pill";
        altPill.style.display = "none";
        root.appendChild(altPill);

        document.body.appendChild(root);
        parts = { root, masks, ring, clickRing, clickPill, altRing, altPill };
        return parts;
    }

    function clamp(value, min, max) {
        return Math.max(min, Math.min(max, value));
    }

    function revealTarget(target) {
        const timeline = target.dataset.wtTarget === "timeline";
        const action = activeClickSelector && !activeClickSelector.startsWith("column:")
            ? target.querySelector(activeClickSelector)
            : null;
        (action || target).scrollIntoView({ behavior: "instant", block: "nearest", inline: "nearest" });
        if (!timeline) return;

        // Leave room for the popover above the timeline when the viewport can fit both.
        const rect = target.getBoundingClientRect();
        const lastTop = window.innerHeight - viewportMargin - rect.height;
        if (lastTop < viewportMargin) return;
        const popover = document.querySelector("[data-wt-popover]");
        const popoverHeight = popover?.getBoundingClientRect().height || 0;
        const firstTop = Math.min(lastTop, viewportMargin + popoverHeight + popoverGap);
        const delta = rect.top - clamp(rect.top, firstTop, lastTop);
        if (Math.abs(delta) >= 1) window.scrollBy({ top: delta, behavior: "instant" });
    }

    function positionPopover(rect, clickRect) {
        const popover = document.querySelector("[data-wt-popover]");
        if (!popover) return;
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const gap = popoverGap;
        const margin = viewportMargin;

        const popRect = popover.getBoundingClientRect();
        const popW = popRect.width || 360;
        const popH = popRect.height || 180;

        let left = rect.left + (rect.width - popW) / 2;
        let top = rect.bottom + gap;
        const above = rect.top - gap - popH;

        if (activePlacement === "right" && rect.right + gap + popW <= vw - margin) {
            left = rect.right + gap;
            top = clamp(rect.top, margin, vh - popH - margin);
        } else if (above >= margin && (activePlacement === "top" || rect.bottom + gap + popH > vh - margin)) {
            top = above;
            left = clamp(left, margin, vw - popW - margin);
        } else if (rect.bottom + gap + popH <= vh - margin) {
            top = rect.bottom + gap;
            left = clamp(left, margin, vw - popW - margin);
        } else if (rect.right + gap + popW <= vw - margin) {
            left = rect.right + gap;
            top = clamp(rect.top, margin, vh - popH - margin);
        } else if (rect.left - gap - popW >= margin) {
            left = rect.left - gap - popW;
            top = clamp(rect.top, margin, vh - popH - margin);
        } else if (activePlacement === "top" && clickRect && clickRect.top - gap - popH >= margin) {
            top = clickRect.top - gap - popH;
        } else if (activePlacement === "top" && clickRect && clickRect.bottom + gap + popH <= vh - margin) {
            top = clickRect.bottom + gap;
        } else {
            // Dock to the edge with the most space around the highlighted action.
            left = clamp(rect.left + margin, margin, vw - popW - margin);
            top = clickRect && clickRect.top + clickRect.bottom > vh ? margin : vh - popH - margin;
        }

        popover.style.left = `${Math.round(clamp(left, margin, vw - popW - margin))}px`;
        popover.style.top = `${Math.round(clamp(top, margin, vh - popH - margin))}px`;
    }

    function resolveClickRect(selector) {
        if (!selector) return null;
        if (selector.startsWith("column:")) {
            const inner = selector.slice("column:".length);
            const els = Array.from(document.querySelectorAll(inner));
            if (!els.length) return null;
            const scroller = els[0].closest(".case-list");
            const bounds = scroller ? scroller.getBoundingClientRect() : null;
            let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
            for (const el of els) {
                const r = el.getBoundingClientRect();
                if (r.width === 0 && r.height === 0) continue;
                if (bounds && (r.bottom <= bounds.top || r.top >= bounds.bottom)) continue;
                left = Math.min(left, r.left);
                right = Math.max(right, r.right);
                top = Math.min(top, bounds ? Math.max(r.top, bounds.top + 36) : r.top);
                bottom = Math.max(bottom, bounds ? Math.min(r.bottom, bounds.bottom - 4) : r.bottom);
            }
            if (!Number.isFinite(left) || bottom <= top) return null;
            return { left, right, top, bottom, width: right - left, height: bottom - top };
        }
        const clickEl = document.querySelector(selector);
        if (!clickEl) return null;
        const cr = clickEl.getBoundingClientRect();
        if (cr.width === 0 && cr.height === 0) return null;
        const documentScroll = clickEl.closest(".document-scroll");
        if (documentScroll) {
            const bounds = documentScroll.getBoundingClientRect();
            if (cr.top < Math.max(0, bounds.top) || cr.bottom > Math.min(window.innerHeight, bounds.bottom)) return null;
        }
        return cr;
    }

    function positionBeacon(ringEl, pillEl, selector, label) {
        const cr = resolveClickRect(selector);
        if (!cr) {
            ringEl.style.display = "none";
            pillEl.style.display = "none";
            return;
        }

        const pad = 4;
        ringEl.style.display = "block";
        ringEl.style.top = `${Math.round(cr.top - pad)}px`;
        ringEl.style.left = `${Math.round(cr.left - pad)}px`;
        ringEl.style.width = `${Math.round(cr.width + pad * 2)}px`;
        ringEl.style.height = `${Math.round(cr.height + pad * 2)}px`;

        pillEl.textContent = `↓ ${label}`;
        pillEl.style.display = "flex";
        const pillW = pillEl.offsetWidth || 130;
        const pillH = pillEl.offsetHeight || 28;
        const vw = window.innerWidth;
        const margin = 10;

        let pillLeft = clamp(cr.left + (cr.width - pillW) / 2, margin, vw - pillW - margin);
        let pillTop = cr.top - pillH - 10;
        if (pillTop < margin) {
            pillTop = cr.bottom + 10;
            pillEl.textContent = `↑ ${label}`;
        }
        pillEl.style.left = `${Math.round(pillLeft)}px`;
        pillEl.style.top = `${Math.round(pillTop)}px`;
    }

    function layout() {
        rafId = 0;
        if (!activeSelector) return;
        const { root, masks, ring, clickRing, clickPill, altRing, altPill } = ensureParts();
        const target = document.querySelector(activeSelector);
        if (!target) {
            root.style.display = "none";
            return;
        }

        let rect = target.getBoundingClientRect();
        if (rect.width === 0 && rect.height === 0) {
            root.style.display = "none";
            return;
        }
        if (revealPending) {
            revealPending = false;
            revealTarget(target);
            rect = target.getBoundingClientRect();
        }

        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const pad = 6;
        const top = clamp(rect.top - pad, 0, vh);
        const left = clamp(rect.left - pad, 0, vw);
        const right = clamp(rect.right + pad, 0, vw);
        const bottom = clamp(rect.bottom + pad, 0, vh);

        root.style.display = "block";

        masks.top.style.cssText = `top:0;left:0;width:${vw}px;height:${top}px;`;
        masks.bottom.style.cssText = `top:${bottom}px;left:0;width:${vw}px;height:${Math.max(0, vh - bottom)}px;`;
        masks.left.style.cssText = `top:${top}px;left:0;width:${left}px;height:${Math.max(0, bottom - top)}px;`;
        masks.right.style.cssText = `top:${top}px;left:${right}px;width:${Math.max(0, vw - right)}px;height:${Math.max(0, bottom - top)}px;`;

        ring.style.top = `${top}px`;
        ring.style.left = `${left}px`;
        ring.style.width = `${Math.max(0, right - left)}px`;
        ring.style.height = `${Math.max(0, bottom - top)}px`;

        positionBeacon(clickRing, clickPill, activeClickSelector, activeClickLabel);
        positionBeacon(altRing, altPill, activeAltSelector, activeAltLabel);
        positionPopover(rect, resolveClickRect(activeClickSelector));
    }

    function scheduleLayout() {
        if (!activeSelector || rafId) return;
        rafId = requestAnimationFrame(layout);
    }

    window.addEventListener("resize", () => {
        revealPending = true;
        scheduleLayout();
    });
    window.addEventListener("scroll", scheduleLayout, true);

    const observer = new MutationObserver((mutations) => {
        if (mutations.some(({ target, attributeName }) =>
            !parts?.root.contains(target) && !(attributeName === "style" && target.matches?.("[data-wt-popover]"))
        )) scheduleLayout();
    });
    if (document.body) {
        observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["style", "class"] });
    } else {
        window.addEventListener("DOMContentLoaded", () => {
            observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["style", "class"] });
        });
    }

    return {
        highlight(selector, placement = "bottom", clickSelector = null, clickLabel = "Klikněte zde",
            altSelector = null, altLabel = "Nebo volitelně", timelineLine = null) {
            activeSelector = selector;
            activePlacement = placement || "bottom";
            activeClickSelector = clickSelector || null;
            activeClickLabel = clickLabel || "Klikněte zde";
            activeAltSelector = altSelector || null;
            activeAltLabel = altLabel || "Nebo volitelně";
            document.documentElement.classList.toggle("wt-document-step", selector === '[data-wt-target="document"]');
            if (timelineLine) {
                document.documentElement.dataset.wtTimelineLine = timelineLine;
            } else {
                delete document.documentElement.dataset.wtTimelineLine;
            }
            revealPending = true;
            scheduleLayout();
            setTimeout(scheduleLayout, 180);
            setTimeout(scheduleLayout, 420);
        },
        clear() {
            activeSelector = null;
            activeClickSelector = null;
            activeAltSelector = null;
            revealPending = false;
            document.documentElement.classList.remove("wt-document-step");
            delete document.documentElement.dataset.wtTimelineLine;
            if (rafId) {
                cancelAnimationFrame(rafId);
                rafId = 0;
            }
            if (parts) {
                parts.root.style.display = "none";
            }
        },
        refresh: scheduleLayout,
    };
})();
