// Layer changes stay in the browser, so they never reload a Plotly chart.
export default function ({ data, parentElement }) {
    const stateKey = Symbol.for("atlas.layer-settings");
    const changed = "atlas-layer-settings-change";
    const state = window[stateKey] ??= { basemap: data.basemaps[0].id, showNhd: false };
    const fieldset = parentElement.querySelector(".basemaps");
    const nhd = parentElement.querySelector('input[type="checkbox"]');
    const panels = [...parentElement.querySelectorAll("details")];
    const canvas = parentElement.host.closest('div[class*="st-key-atlas_map_canvas_"]');
    const radios = data.basemaps.map(({id, name}) => {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "radio";
        input.name = "basemap";
        input.value = id;
        label.append(input, name);
        fieldset.append(label);
        return input;
    });
    let map;
    let frame = 0;

    function setVisibility(id, visible) {
        const visibility = visible ? "visible" : "none";
        if (map.getLayer(id) && map.getLayoutProperty(id, "visibility") !== visibility) {
            map.setLayoutProperty(id, "visibility", visibility);
        }
    }

    function refresh() {
        for (const radio of radios) radio.checked = radio.value === state.basemap;
        nhd.checked = state.showNhd;
        if (!map) return;
        for (const {id} of data.basemaps) setVisibility(id, id === state.basemap);
        setVisibility("atlas-nhd", state.showNhd);
    }

    function bindMap() {
        frame = 0;
        const plot = canvas.querySelector(".js-plotly-plot");
        // Plotly exposes the MapLibre instance through its owning subplot.
        const subplot = plot?._fullLayout?.map ?? plot?._fullLayout?.mapbox;
        const current = subplot?._subplot?.map;
        if (map !== current) {
            map?.off("styledata", schedule);
            map = current;
            map?.on("styledata", schedule);
        }
        refresh();
    }

    function schedule() {
        if (!frame) frame = requestAnimationFrame(bindMap);
    }

    function change(event) {
        if (event.target === nhd) state.showNhd = nhd.checked;
        else state.basemap = event.target.value;
        window.dispatchEvent(new Event(changed));
    }

    function closeOtherPanels(event) {
        const path = event.composedPath();
        for (const panel of panels) {
            if (panel.open && !path.includes(panel)) panel.open = false;
        }
    }

    function closeOnEscape(event) {
        if (event.key !== "Escape") return;
        const path = event.composedPath();
        for (const panel of panels) {
            if (panel.open && path.includes(panel)) {
                panel.open = false;
                panel.querySelector("summary").focus();
            }
        }
    }

    const toolbar = parentElement.querySelector(".toolbar");
    const observer = new MutationObserver(schedule);
    observer.observe(canvas, { childList: true, subtree: true });
    toolbar.addEventListener("change", change);
    window.addEventListener(changed, refresh);
    document.addEventListener("pointerdown", closeOtherPanels);
    document.addEventListener("keydown", closeOnEscape);
    schedule();

    return () => {
        observer.disconnect();
        if (frame) cancelAnimationFrame(frame);
        map?.off("styledata", schedule);
        toolbar.removeEventListener("change", change);
        window.removeEventListener(changed, refresh);
        document.removeEventListener("pointerdown", closeOtherPanels);
        document.removeEventListener("keydown", closeOnEscape);
        for (const radio of radios) radio.parentElement.remove();
    };
}
