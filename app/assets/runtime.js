(() => {
  if (window.__fxRuntime) return;
  window.__fxRuntime = true;

  const root = document.documentElement;
  const ease = "cubic-bezier(0.22, 1, 0.36, 1)";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const cssPixels = (name) => parseFloat(getComputedStyle(root).getPropertyValue(name)) || 0;

  const formatUsd = (value) => {
    const [whole, cents] = value.toFixed(2).split(".");
    return "$" + whole.replace(/\B(?=(\d{3})+(?!\d))/g, ".") + "," + cents;
  };

  // Streamlit rebuilds the active nav item on every page switch, so the green
  // line is drawn once here and slid from the previous item to the new one.
  let indicator = null;
  let previous = null;
  let observed = null;
  const resizeObserver = new ResizeObserver(() => placeIndicator(false));

  const placeIndicator = (animate) => {
    const active = document.querySelector(".fx-nav__item--active");
    if (!active) return;
    if (observed !== active) {
      resizeObserver.disconnect();
      resizeObserver.observe(active);
      const nav = active.closest(".st-key-fx_nav");
      if (nav) nav.querySelectorAll("p, .fx-nav__item").forEach((item) => resizeObserver.observe(item));
      observed = active;
    }
    const box = active.getBoundingClientRect();
    if (!box.width) return;
    const pad = parseFloat(getComputedStyle(active).paddingLeft) || 0;
    const height = cssPixels("--fx-underline-h");
    const target = {
      name: active.textContent,
      left: box.left + pad,
      width: box.width - 2 * pad,
      top: box.bottom - cssPixels("--fx-underline-bottom") - height,
      height,
    };

    if (!indicator) {
      indicator = document.createElement("div");
      indicator.className = "fx-nav-indicator";
      document.body.appendChild(indicator);
      root.classList.add("fx-js-nav");
    }
    indicator.style.left = target.left + "px";
    indicator.style.top = target.top + "px";
    indicator.style.width = target.width + "px";
    indicator.style.height = target.height + "px";

    if (animate && previous && previous.name !== target.name && !reduceMotion) {
      indicator.animate(
        [
          { left: previous.left + "px", width: previous.width + "px" },
          { left: target.left + "px", width: target.width + "px" },
        ],
        { duration: 480, easing: ease },
      );
    }
    previous = target;
  };

  // The price counts up from zero each time a new estimate is shown.
  const animatePrices = () => {
    document.querySelectorAll(".fx-price__amount[data-amount]").forEach((element) => {
      const key = element.dataset.amount + "|" + element.dataset.run;
      if (element.dataset.counted === key) return;
      element.dataset.counted = key;
      const value = parseFloat(element.dataset.amount);
      const finalText = formatUsd(value);
      if (!Number.isFinite(value) || reduceMotion) {
        element.textContent = finalText;
        return;
      }
      const start = performance.now();
      const duration = 900;
      const step = (now) => {
        const progress = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - progress, 4);
        element.textContent = progress < 1 ? formatUsd(value * eased) : finalText;
        if (progress < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  };

  let scheduled = false;
  const refresh = () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      placeIndicator(true);
      animatePrices();
    });
  };

  new MutationObserver(refresh).observe(document.body, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["class", "data-amount", "data-run"],
  });
  window.addEventListener("resize", () => placeIndicator(false));
  if (document.fonts) document.fonts.ready.then(() => placeIndicator(false));
  refresh();
})();
