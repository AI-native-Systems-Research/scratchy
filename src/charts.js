// Draws every [data-chart] with Carbon Charts, from the data and options the
// site build rendered. A ratio heatmap stores log2(ratio), so a factor of two
// either way is the same distance from ×1; each of its cells carries its
// tooltip — the verdict as a heading, its facts as label–value rows — which
// its tooltip shows in place of the one Carbon builds itself.
//
// Not until the page has loaded: this script runs while the page is still
// being parsed, but the Carbon components that lay it out (cds-stack,
// cds-grid, cds-tile) are ES modules, which run only after parsing. A chart
// drawn before then sizes itself to a layout that is not final, and can keep
// that wrong geometry (a heatmap's columns came out uneven) even after it is
// resized. `load` waits for those modules and the stylesheets; the fonts can
// still move text, so wait for them too.
//
// Then each chart is drawn when it comes within a screen of the viewport, not
// all at once: a performance page carries hundreds, and drawing them in one
// go held the first paint back by the cost of all of them. The build sizes
// every mount as Carbon will (charts.rs), so a chart drawn late moves nothing.
// A chart in a hidden switcher panel is clipped to nothing (styles.css), so it
// is drawn when its panel is shown, at its real size.
//
// A page may keep its charts' data apart from its HTML, in a JSON file of one
// spec an id that a <meta name="chart-data"> names (charts.rs keep_apart): its
// mounts carry data-chart-id, and the file is fetched once, with the fonts,
// before any is drawn. A mount carrying data-chart holds its spec itself.
//
// The page follows the reader's system theme, Carbon's white or g100 class on
// <html> (chrome.rs), and so does every chart: the build gives each colour
// for both, and when the class changes the charts redraw in the new one.
(function () {
  // Carbon Charts' name for the page's theme, and the key of its colours.
  function theme() {
    return document.documentElement.classList.contains('cds--g100')
      ? { carbon: 'g100', key: 'dark' }
      : { carbon: 'white', key: 'light' };
  }
  // The spec's options in the theme: its colours, each {light, dark}, as
  // the one Carbon draws there.
  function themed(options, t) {
    var out = Object.assign({}, options, { theme: t.carbon });
    var color = options.color;
    if (color && color.scale) {
      var scale = {};
      Object.keys(color.scale).forEach(function (group) { scale[group] = color.scale[group][t.key]; });
      out.color = { scale: scale };
    } else if (color && color.gradient) {
      out.color = { gradient: { colors: color.gradient.colors.map(function (c) { return c[t.key]; }) } };
    }
    return out;
  }
  // The ratio maps' colour-range zoom: one span for the whole page, in octaves
  // either way from ×1, every scale and every ratio map together. The build's
  // span (the scale's data-span) is the floor — narrower would colour
  // run-to-run noise (×0.96 to ×1.04, the gray middle step) as signal — and
  // ×1024 the cap. A page with no ratio scale never initializes: every zoom
  // call is a no-op. `moved` says a zoom was applied at least once, so the
  // summary squares' build-time colours are left alone until one is.
  var span = null, floor = 0, moved = false;
  var ratioCharts = [];
  var CAP = 10;
  function zoomed() {
    if (span === null) {
      var scale = document.querySelector('div[data-span]');
      floor = scale ? Number(scale.getAttribute('data-span')) : 0;
      span = floor;
    }
    return span;
  }
  // The domain of a ratio heatmap's spec, taking the page's span. Mutated in
  // place: highlightSteps holds the same object, and reads it per hover.
  function zoomDomain(spec) {
    var domain = spec.options.heatmap.colorDomain;
    if (domain) { domain.min = -span; domain.max = span; }
  }
  function applyZoom(next) {
    if (!zoomed()) return;
    span = Math.min(CAP, Math.max(floor, next));
    moved = true;
    ratioCharts.forEach(function (d) {
      zoomDomain(d.spec);
      d.chart.model.setOptions(themed(d.spec.options, theme()));
    });
    recolorSquares();
    relabelScales();
    document.querySelectorAll('[data-zoom-in]').forEach(function (b) { b.disabled = span >= CAP; });
    document.querySelectorAll('[data-zoom-out]').forEach(function (b) { b.disabled = span <= floor; });
  }
  // The summary maps' squares are plain HTML the build coloured; a zoom
  // re-colours them from a scale's own swatches, resolved for the page's
  // theme the way their light-dark() inline colours resolve. The swatches
  // stand fastest at the top; data-step counts from the slowest, the way the
  // heatmap's colours do.
  function recolorSquares() {
    if (!moved) return;
    var scale = document.querySelector('div[data-span]');
    var swatches = scale ? scale.querySelectorAll('[data-step]') : [];
    if (!swatches.length) return;
    var steps = swatches.length;
    var colours = {};
    swatches.forEach(function (s) {
      colours[s.getAttribute('data-step')] = getComputedStyle(s).backgroundColor;
    });
    document.querySelectorAll('[data-log2]').forEach(function (square) {
      var log2 = square.getAttribute('data-log2');
      if (!log2) return;
      var step = Math.floor((Number(log2) + span) / (2 * span) * steps);
      step = Math.min(steps - 1, Math.max(0, step));
      var colour = colours[step];
      square.style.background = colour;
      square.style.color = luminance(colour) > 0.4 ? '#161616' : '#ffffff';
    });
  }
  // Every scale's end labels and their definitions follow the zoom; the
  // middle, ×1, never moves. The build wrote the floor's own words, so zooming
  // back to the floor writes the same ones back.
  function relabelScales() {
    if (!zoomed()) return;
    var fast = Math.pow(2, span);
    var slow = fast <= 8 ? '×' + 1 / fast : '×1/' + fast;
    var quarter = fast === 4 ? 'a quarter' : '1/' + fast;
    document.querySelectorAll('div[data-span]').forEach(function (scale) {
      relabel(scale.querySelector('[data-end="fast"]'), '×' + fast,
        'scratchy at least ' + fast + ' times as fast as the engine the map compares it with; anything faster takes this colour too.');
      relabel(scale.querySelector('[data-end="slow"]'), slow,
        'scratchy at most ' + quarter + ' as fast as the engine the map compares it with, ' + fast + ' times slower; anything slower takes this colour too.');
    });
  }
  function relabel(end, factor, definition) {
    if (!end) return;
    var strong = end.querySelector('strong');
    if (strong) strong.textContent = factor;
    var tip = end.querySelector('span[slot="definition"]');
    if (tip) tip.textContent = definition;
  }
  function drawNear() {
    var drawn = [];
    var current = theme();
    var near = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.intersectionRatio === 0) return;
        near.unobserve(e.target);
        drawn.push(draw(e.target, current));
      });
    }, { rootMargin: '100% 0px' });
    document.querySelectorAll('[data-chart], [data-chart-id]').forEach(function (el) { near.observe(el); });
    new MutationObserver(function () {
      var t = theme();
      if (t.key === current.key) return;
      current = t;
      drawn.forEach(function (d) { d.chart.model.setOptions(themed(d.options, t)); });
      // A zoomed page's summary squares took fixed colours; they follow the
      // theme now, as their light-dark() ones would have.
      recolorSquares();
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  }
  // Draws one chart in the theme `t`.
  function draw(el, t) {
    var charts = { groupedbar: Charts.GroupedBarChart, combo: Charts.ComboChart, heatmap: Charts.HeatmapChart, bubble: Charts.BubbleChart };
    var id = el.getAttribute('data-chart-id');
    // The side file's specs arrive parsed; an inline one is its attribute's text.
    var spec = id === null ? JSON.parse(el.getAttribute('data-chart')) : specs[Number(id)];
    // A ratio heatmap joins the zoom: its domain takes the page's span before
    // its first draw, for a zoom that moved while it was still off screen.
    if (spec.ratio && spec.options.heatmap && zoomed()) zoomDomain(spec);
    // A heatmap whose points carry a tip: Carbon's own tooltip lists the two
    // axes and the cell's value, six lines that wrap and never say who won
    // the cell. The build wrote each cell's facts instead — model, machine,
    // shapes, each side's value — under the verdict as a heading. Each row is
    // two columns, label dimmed on the left, so nothing wraps; the heading is
    // bold. Carbon passes the tooltip's own rows, so the hovered cell is the
    // one whose axis values they name; a point with no tip keeps Carbon's.
    if (spec.kind === 'heatmap' && spec.data.some(function (p) { return p.tip; })) {
      spec.options.tooltip = {
        customHTML: function (items, fallback) {
          var x = items[0] && items[0].value, y = items[1] && items[1].value;
          var point = null;
          for (var i = 0; i < spec.data.length; i++) {
            if (spec.data[i].x === x && spec.data[i].y === y) { point = spec.data[i]; break; }
          }
          if (!point || !point.tip) return fallback;
          var row = function (r) {
            return '<span style="display: flex; justify-content: space-between; gap: 1rem">' +
              '<span style="opacity: 0.65">' + r[0] + '</span><span>' + r[1] + '</span></span>';
          };
          // The winner's name is a chip in its series colour — the same
          // purple/teal the chart's own series carry, read through the tip's
          // {light, dark} pair so it survives a theme switch.
          var tag = point.tip.tag;
          var chip = tag
            ? ' <span style="display: inline-block; padding: 0 0.4rem; border-radius: 0.375rem; background: ' +
              tag[0][theme().key] + '; color: #fff">' + tag[1] + '</span>'
            : '';
          return '<strong style="display: block; margin-bottom: 2px">' + point.tip.head + chip + '</strong>' +
            point.tip.rows.map(row).join('');
        },
      };
    }
    // A log axis's ticks are the measured steps: print them as they are,
    // not in d3's SI style (4096 as "4.096k"), or as the build named them
    // (model sizes as "2b"). Carbon takes a formatter only as a function,
    // which the JSON cannot carry.
    var bottom = spec.options.axes && spec.options.axes.bottom;
    if (bottom && bottom.scaleType === 'log' && bottom.ticks) {
      var at = bottom.ticks.values, names = bottom.ticks.labels;
      bottom.ticks.formatter = names
        ? function (v) { var k = at.indexOf(v); return k >= 0 ? names[k] : String(v); }
        : String;
    }
    // Carbon's own tooltip, its series called what they are: a server, not a "Group", a
    // bubble's requests counted, not its radius (the square root of the count, so its area is
    // the count), and its timings to three significant figures. Carbon maps radius linearly onto
    // its range, which it takes only as a function: the range ends at the unit radius times the
    // extremes, so one request draws at the unit.
    if (spec.kind === 'bubble') {
      var unit = spec.unit_radius, label = spec.options.bubble.radiusLabel;
      spec.options.tooltip = {
        groupLabel: 'Server',
        valueFormatter: function (value, l) {
          if (l === label) return String(Math.round(value * value));
          return typeof value === 'number' ? String(Number(value.toPrecision(3))) : value;
        },
      };
      spec.options.bubble.radiusRange = function (size, data) {
        var rs = data.map(function (d) { return d.radius; });
        return [unit * Math.min.apply(null, rs), unit * Math.max.apply(null, rs)];
      };
    }
    var chart = new charts[spec.kind](el, { data: spec.data, options: themed(spec.options, t) });
    // Drawn ratio heatmaps are the set the zoom re-domains.
    if (spec.ratio && spec.options.heatmap) ratioCharts.push({ chart: chart, spec: spec });
    // Its own block's scale first: a page of several glances has one scale each, under one id.
    var block = el.closest('[data-glance]');
    var scale = el.dataset.scale &&
      ((block && block.querySelector('[id^="' + el.dataset.scale + '"]')) || document.getElementById(el.dataset.scale));
    if (scale) highlightSteps(chart, spec, scale);
    if (spec.kind === 'combo') {
      var dashed = spec.dashed || [];
      labelGaps(el, chart, spec.data);
      dashLines(el, dashed);
      chart.services.events.addEventListener('render-finished', function () {
        labelGaps(el, chart, spec.data);
        dashLines(el, dashed);
      });
    }
    if (spec.kind === 'bubble') {
      squarePlot(el, chart);
      chart.services.events.addEventListener('render-finished', function () { squarePlot(el, chart); });
    }
    if (spec.ratio) {
      labelFactors(el, spec.data);
      chart.services.events.addEventListener('render-finished', function () { labelFactors(el, spec.data); });
    }
    return { chart: chart, options: spec.options };
  }
  // A bubble chart's plotting area square, whatever its axes take: Carbon fits the left axis into the
  // mount's width and the bottom one into its height, and they take different amounts, so a
  // square mount draws an oblong plot. Grow or shrink the mount's height by the difference,
  // once it settles (a resize redraws, and this runs again; within a pixel it stops).
  function squarePlot(el, chart) {
    var grid = el.querySelector('rect.chart-grid-backdrop');
    if (!grid) return;
    var r = grid.getBoundingClientRect();
    var diff = r.width - r.height;
    if (Math.abs(diff) < 1) return;
    el.style.height = (el.getBoundingClientRect().height + diff) + 'px';
  }
  // Writes the factor, "×2.4", in each square the build marked a highlight,
  // to two figures so it fits the overview's small squares; a quarter of the
  // square's width, up to 14px in the machines' larger ones. Carbon's heatmap
  // has no cell labels and empties its container on every draw (resizes too),
  // so this runs after each: the label goes in the square's own group
  // (Carbon's g.cell, d3-bound to {value, index}, index into the data), in
  // the square's own units. Dark text on a light square, white on a dark one;
  // the label lets the pointer through to the square, so its tooltip and the
  // scale highlight still work.
  function labelFactors(el, data) {
    el.querySelectorAll('g.cell').forEach(function (cell) {
      var point = cell.__data__;
      var square = cell.querySelector('rect.heat');
      if (!square || !point || point.value === null || point.index === -1) return;
      if (!data[point.index].highlight) return;
      var w = Number(square.getAttribute('width'));
      var h = Number(square.getAttribute('height'));
      var text = cell.querySelector('text') || cell.appendChild(document.createElementNS('http://www.w3.org/2000/svg', 'text'));
      text.textContent = '×' + Math.pow(2, point.value).toPrecision(2);
      text.setAttribute('x', w / 2);
      text.setAttribute('y', h / 2);
      text.setAttribute('text-anchor', 'middle');
      text.setAttribute('dominant-baseline', 'central');
      text.setAttribute('pointer-events', 'none');
      text.style.fontSize = Math.min(14, w / 4) + 'px';
      text.style.fontWeight = 'bold';
      text.style.fill = luminance(getComputedStyle(square).fill) > 0.4 ? '#161616' : '#ffffff';
    });
  }
  // Writes the factor, "×3.1", in a sparkline's fill at each step the build
  // marked a highlight (that step's fill point carries it), midway between
  // the lines; at the first and last steps, inside the chart. Carbon draws no
  // labels on areas either: placed with the chart's own scales, in the group
  // its fills are drawn in, again after every draw.
  function labelGaps(el, chart, data) {
    var area = el.querySelector('path.area');
    if (!area) return;
    var layer = area.parentNode;
    layer.querySelectorAll('text[data-factor]').forEach(function (t) { t.remove(); });
    var x = chart.services.cartesianScales.getMainXScale();
    var y = chart.services.cartesianScales.getMainYScale();
    var keys = data.map(function (p) { return p.key; });
    var first = Math.min.apply(null, keys), last = Math.max.apply(null, keys);
    data.forEach(function (p) {
      if (p.factor === undefined) return;
      var text = layer.appendChild(document.createElementNS('http://www.w3.org/2000/svg', 'text'));
      text.setAttribute('data-factor', '');
      text.textContent = '×' + p.factor.toPrecision(2);
      var anchor = p.key === first ? 'start' : p.key === last ? 'end' : 'middle';
      text.setAttribute('x', x(p.key) + (anchor === 'start' ? 2 : anchor === 'end' ? -2 : 0));
      text.setAttribute('y', y((p.upper + p.lower) / 2));
      text.setAttribute('text-anchor', anchor);
      text.setAttribute('dominant-baseline', 'central');
      text.setAttribute('pointer-events', 'none');
      text.style.fontSize = '9px';
      text.style.fontWeight = 'bold';
      text.style.fill = 'var(--cds-text-primary)';
    });
  }
  // Dashes the lines the build named in `dashed`: a timeline's carried
  // rival (its line on past its last measurement), an ECDF's median line.
  // Carbon has no dashed-line option, so this finds their paths by their
  // dataset's name and dashes them, again after every draw.
  function dashLines(el, dashed) {
    el.querySelectorAll('path.line').forEach(function (path) {
      var name = path.__data__ && path.__data__.name;
      if (dashed.indexOf(name) >= 0) path.setAttribute('stroke-dasharray', '4, 3');
    });
  }
  // The relative luminance of an "rgb(r, g, b)" colour, 0 black to 1 white.
  function luminance(rgb) {
    var c = (rgb.match(/[\d.]+/g) || [0, 0, 0]).slice(0, 3).map(function (v) {
      v = v / 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  }
  // While the pointer is on a heatmap square, outline its step in the colour
  // scale: the same equal slices of the colour range the heatmap colours by.
  function highlightSteps(chart, spec, scale) {
    var range = spec.options.heatmap.colorDomain;
    var steps = scale.querySelectorAll('[data-step]').length;
    function clear() {
      scale.querySelectorAll('[data-active]').forEach(function (s) { s.removeAttribute('data-active'); });
    }
    chart.services.events.addEventListener('heatmap-mouseover', function (e) {
      clear();
      var value = e.detail.datum && e.detail.datum.value;
      if (value === null || value === undefined) return;
      var step = Math.floor((value - range.min) / (range.max - range.min) * steps);
      step = Math.min(steps - 1, Math.max(0, step));
      var swatch = scale.querySelector('[data-step="' + step + '"]');
      if (swatch) swatch.setAttribute('data-active', '');
    });
    chart.services.events.addEventListener('heatmap-mouseout', clear);
  }
  // The side file's specs, by id: empty for a page that carries them inline.
  var specs = [];
  function sideFile() {
    var meta = document.querySelector('meta[name="chart-data"]');
    if (!meta) return Promise.resolve();
    return fetch(meta.getAttribute('content'))
      .then(function (r) {
        if (!r.ok) throw new Error(r.status + ' ' + r.statusText);
        return r.json();
      })
      .then(function (list) { specs = list; });
  }
  function whenLaidOut() {
    Promise.all([document.fonts.ready, sideFile()]).then(drawNear, function (e) {
      // No data, no charts: say so where each would be, not leave it blank.
      document.querySelectorAll('[data-chart-id]').forEach(function (el) {
        el.textContent = 'Chart data did not load (' + e.message + '); reload the page.';
      });
    });
  }
  // The zoom buttons, wherever on the page they are (a scale may sit in a
  // hidden switcher panel): one delegation for them all.
  document.addEventListener('click', function (e) {
    var button = e.target && e.target.closest && e.target.closest('[data-zoom-in], [data-zoom-out]');
    if (!button || button.disabled) return;
    applyZoom(zoomed() + (button.hasAttribute('data-zoom-in') ? 1 : -1));
  });
  if (document.readyState === 'complete') whenLaidOut();
  else window.addEventListener('load', whenLaidOut, { once: true });
})();
