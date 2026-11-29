(() => {
  if (window.__fxRuntime) return;
  window.__fxRuntime = true;

  const root = document.documentElement;
  const ease = "cubic-bezier(0.22, 1, 0.36, 1)";
  const duration = 420;
  const baseWidth = 100;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const cssPixels = (name) => parseFloat(getComputedStyle(root).getPropertyValue(name)) || 0;

  const formatUsd = (value) => {
    const [whole, cents] = value.toFixed(2).split(".");
    return "$" + whole.replace(/\B(?=(\d{3})+(?!\d))/g, ".") + "," + cents;
  };

  // Streamlit rebuilds the active nav item on every page switch, so the green
  // line is a single fixed element that moves between items. It only animates
  // transform, which runs on the compositor and is not slowed down while the
  // new page renders, and it starts on click instead of waiting for the server.
  let indicator = null;
  let current = null;
  let observed = null;
  let pendingName = null;
  const resizeObserver = new ResizeObserver(() => syncToActive(false));

  const ensureIndicator = () => {
    if (indicator) return indicator;
    indicator = document.createElement("div");
    indicator.className = "fx-nav-indicator";
    indicator.style.width = baseWidth + "px";
    document.body.appendChild(indicator);
    root.classList.add("fx-js-nav");
    return indicator;
  };

  const transformFor = (target) => `translate3d(${target.left}px, 0, 0) scaleX(${target.width / baseWidth})`;

  const measure = (element) => {
    const box = element.getBoundingClientRect();
    if (!box.width) return null;
    const height = cssPixels("--fx-underline-h");
    const reference = document.querySelector(".fx-nav__item--active") || element;
    return {
      name: element.textContent.trim(),
      left: box.left,
      width: box.width,
      top: reference.getBoundingClientRect().bottom - cssPixels("--fx-underline-bottom") - height,
      height,
    };
  };

  const moveTo = (target, animate) => {
    const bar = ensureIndicator();
    bar.style.top = target.top + "px";
    bar.style.height = target.height + "px";
    const to = transformFor(target);
    if (animate && current && current.name !== target.name && !reduceMotion) {
      bar.getAnimations().forEach((animation) => animation.cancel());
      bar.animate([{ transform: transformFor(current) }, { transform: to }], { duration, easing: ease });
    }
    bar.style.transform = to;
    current = target;
  };

  const syncToActive = (animate) => {
    const active = document.querySelector(".fx-nav__item--active");
    if (!active) return;
    if (observed !== active) {
      resizeObserver.disconnect();
      resizeObserver.observe(active);
      const nav = active.closest(".st-key-fx_nav");
      if (nav) nav.querySelectorAll("p, .fx-nav__item").forEach((item) => resizeObserver.observe(item));
      observed = active;
    }
    const target = measure(active);
    if (!target) return;
    if (pendingName === target.name) {
      pendingName = null;
      const aligned = current && Math.abs(current.left - target.left) < 1 && Math.abs(current.width - target.width) < 1;
      if (!aligned) moveTo(target, false);
      return;
    }
    moveTo(target, animate);
  };

  document.addEventListener(
    "click",
    (event) => {
      const link = event.target.closest(".st-key-fx_nav [data-testid='stPageLink-NavLink']");
      if (!link) return;
      const target = measure(link.querySelector("p") || link);
      if (!target) return;
      pendingName = target.name;
      moveTo(target, true);
    },
    true,
  );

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
      const countDuration = 900;
      const step = (now) => {
        const progress = Math.min(1, (now - start) / countDuration);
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
      syncToActive(true);
      animatePrices();
    });
  };

  new MutationObserver(refresh).observe(document.body, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["class", "data-amount", "data-run"],
  });
  window.addEventListener("resize", () => syncToActive(false));
  if (document.fonts) document.fonts.ready.then(() => syncToActive(false));
  refresh();
})();
