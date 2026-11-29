/*
 * 校对-应用视图.jsx
 * 作用：把当前文档停在“上层图层的蒙版”上，并把视图缩放到 100%（再用 Alt+滚轮往上滚到 146~150）
 * 用法：Photoshop 菜单 文件 > 脚本 > 浏览...  选中本文件
 *      （建议录成动作并绑定 F2，以后一键执行）
 * 说明：PS 脚本接口设不了 150% 这类中间值，只认 100 / 200 / 300 档位
 */

#target photoshop

var ZOOM_PERCENT = 100;          // 档位：100 / 200 / 300（之后用 Alt+滚轮微调）
var LAYER_KEYWORD = "上层";       // 找图层时优先匹配的名字关键字
var SHOW_MASK_VIEW = false;  // false = 打开显示原图（编辑目标仍是蒙版，想临时看蒙版按 \）；true = 打开直接显示蒙版灰度

// ---------- 工具函数 ----------
function hasUserMask(layer) {
    try {
        var ref = new ActionReference();
        ref.putIdentifier(charIDToTypeID("Lyr "), layer.id);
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
    // 1) 名字含“上层”且有蒙版
    for (i = 0; i < all.length; i++) {
        if (all[i].name.indexOf(LAYER_KEYWORD) >= 0 && hasUserMask(all[i])) return all[i];
    }
    // 2) 退而求其次：最上面带蒙版的图层
    for (i = 0; i < all.length; i++) {
        if (hasUserMask(all[i])) return all[i];
    }
    return null;
}

function selectMaskChannel() {
    var desc = new ActionDescriptor();
    var ref = new ActionReference();
    ref.putEnumerated(charIDToTypeID("Chnl"), charIDToTypeID("Chnl"), charIDToTypeID("Msk "));
    desc.putReference(charIDToTypeID("null"), ref);
    // MkVs = true  ：把蒙版通道“显示”出来，画布变成蒙版灰度图
    // MkVs = false ：只把蒙版设为编辑目标，画布保持原图（推荐，配合 \ 键随时看蒙版）
    desc.putBoolean(charIDToTypeID("MkVs"), SHOW_MASK_VIEW);
    executeAction(charIDToTypeID("slct"), desc, DialogModes.NO);
}

function setZoom(pct) {
    try {
        var desc = new ActionDescriptor();
        var ref = new ActionReference();
        ref.putProperty(charIDToTypeID("Prpr"), stringIDToTypeID("zoom"));
        ref.putEnumerated(charIDToTypeID("Dcmn"), charIDToTypeID("Ordn"), charIDToTypeID("Trgt"));
        desc.putReference(charIDToTypeID("null"), ref);
        desc.putUnitDouble(stringIDToTypeID("zoom"), charIDToTypeID("#Prc"), pct);
        executeAction(charIDToTypeID("setd"), desc, DialogModes.NO);
        return true;
    } catch (e) {
        // 这版 PS 不允许直接写 zoom，退回菜单档位：先 100%，再按需放大一档（200%）
        try { app.runMenuItem(stringIDToTypeID("actualPixels")); } catch (e2) {}
        if (pct >= 200) { try { app.runMenuItem(stringIDToTypeID("zoomIn")); } catch (e3) {} }
        return false;
    }
}

function applyView(doc) {
    var layer = pickMaskLayer(doc);
    if (layer) {
        doc.activeLayer = layer;
        selectMaskChannel();
    }
    setZoom(ZOOM_PERCENT);
}

// ---------- 主流程 ----------
(function () {
    if (app.documents.length === 0) {
        alert("没有打开的文档。");
        return;
    }
    var oldDialogs = app.displayDialogs;
    app.displayDialogs = DialogModes.NO;
    try {
        applyView(app.activeDocument);
    } finally {
        app.displayDialogs = oldDialogs;
    }
})();
