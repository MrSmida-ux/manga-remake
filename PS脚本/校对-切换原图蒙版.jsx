/*
 * 校对-切换原图蒙版.jsx
 * 作用：一键在「原图」和「蒙版灰度」之间来回切，不用记 Ctrl+几
 * 用法：建议录成动作并绑定 F3；每按一次切一次
 *      · 灰度文档（本项目的 PSD 都是灰度）通道是「灰色 + 图层蒙版」两个，手按是 Ctrl+1 / Ctrl+2
 *      · 本脚本会自动判断当前状态，所以不管灰度还是 RGB、不管通道几个都能用
 */

#target photoshop

var LAYER_KEYWORD = "上层";

function cTID(s) { return charIDToTypeID(s); }

function hasUserMask(layer) {
    try {
        var ref = new ActionReference();
        ref.putIdentifier(cTID("Lyr "), layer.id);
        var d = executeActionGet(ref);
        var key = stringIDToTypeID("hasUserMask");
        return d.hasKey(key) ? d.getBoolean(key) : false;
    } catch (e) {
        return false;
    }
}

function collectLayers(container, out) {
    for (var i = 0; i < container.layers.length; i++) {
        var l = container.layers[i];
        out.push(l);
        if (l.typename === "LayerSet") collectLayers(l, out);
    }
    return out;
}

function pickMaskLayer(doc) {
    var all = collectLayers(doc, []);
    var i;
    for (i = 0; i < all.length; i++) {
        if (all[i].name.indexOf(LAYER_KEYWORD) >= 0 && hasUserMask(all[i])) return all[i];
    }
    for (i = 0; i < all.length; i++) {
        if (hasUserMask(all[i])) return all[i];
    }
    return null;
}

// 复合通道（第 1 个通道）的眼睛是否亮着：亮 = 当前看的是原图
function compositeVisible() {
    try {
        var ref = new ActionReference();
        ref.putIndex(cTID("Chnl"), 1);
        var d = executeActionGet(ref);
        if (d.hasKey(cTID("Vsbl"))) return d.getBoolean(cTID("Vsbl"));
        if (d.hasKey(stringIDToTypeID("visibility"))) return d.getBoolean(stringIDToTypeID("visibility"));
    } catch (e) {}
    return true;
}

function selectMask(show) {
    var desc = new ActionDescriptor();
    var ref = new ActionReference();
    ref.putEnumerated(cTID("Chnl"), cTID("Chnl"), cTID("Msk "));
    desc.putReference(cTID("null"), ref);
    desc.putBoolean(cTID("MkVs"), show);
    executeAction(cTID("slct"), desc, DialogModes.NO);
}

(function () {
    if (app.documents.length === 0) return;
    var doc = app.activeDocument;
    var oldDialogs = app.displayDialogs;
    app.displayDialogs = DialogModes.NO;
    try {
        var layer = null;
        try {
            if (doc.activeLayer && doc.activeLayer.typename === "ArtLayer" && hasUserMask(doc.activeLayer)) {
                layer = doc.activeLayer;
            }
        } catch (e) {}
        if (!layer) layer = pickMaskLayer(doc);
        if (!layer) return;   // 没有可用的蒙版就不做动作

        try {
            if (doc.activeLayer.id !== layer.id) doc.activeLayer = layer;
        } catch (e2) {
            doc.activeLayer = layer;
        }

        // 看原图 → 切到蒙版；看蒙版 → 切回原图
        selectMask(compositeVisible());
    } finally {
        app.displayDialogs = oldDialogs;
    }
})();
