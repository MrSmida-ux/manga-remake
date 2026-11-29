/*
 * 校对-下一张.jsx
 * 作用：保存当前 PSD → 关闭 → 打开同文件夹里的下一张 → 自动停在“上层图层蒙版”+ 100%（再 Alt+滚轮微调）
 * 用法：Photoshop 菜单 文件 > 脚本 > 浏览...  选中本文件
 *      建议：动作面板新建动作 → 录制 → 文件>脚本>本脚本 → 停止 → 给动作设功能键 F2
 *      之后每张改完按 F2 即可跳到下一张（最后一张会提示）
 */

#target photoshop

var ZOOM_PERCENT = 100;   // 档位：100 / 200 / 300（100 之后用 Alt+滚轮微调到 146~150）
var LAYER_KEYWORD = "上层";
var SHOW_MASK_VIEW = false;  // false = 打开显示原图（编辑目标仍是蒙版，想临时看蒙版按 \）；true = 打开直接显示蒙版灰度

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
    for (i = 0; i < all.length; i++) {
        if (all[i].name.indexOf(LAYER_KEYWORD) >= 0 && hasUserMask(all[i])) return all[i];
    }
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

// 自然排序：0002 < 0010 < 100 这样按数字大小排
function naturalCompare(a, b) {
    var ax = a.name.toLowerCase().match(/(\d+|\D+)/g) || [];
    var bx = b.name.toLowerCase().match(/(\d+|\D+)/g) || [];
    var n = Math.min(ax.length, bx.length);
    for (var i = 0; i < n; i++) {
        var an = parseInt(ax[i], 10);
        var bn = parseInt(bx[i], 10);
        if (!isNaN(an) && !isNaN(bn)) {
            if (an !== bn) return an - bn;
        } else if (ax[i] !== bx[i]) {
            return ax[i] < bx[i] ? -1 : 1;
        }
    }
    return ax.length - bx.length;
}

function psdFilesIn(folder) {
    var files = folder.getFiles(function (f) { return /\.psd$/i.test(f.name) && f instanceof File; });
    files.sort(naturalCompare);
    return files;
}

(function () {
    if (app.documents.length === 0) {
        alert("没有打开的文档。");
        return;
    }
    var doc = app.activeDocument;
    if (!doc.fullName) {
        alert("当前文档还没保存成文件，无法判断下一张。");
        return;
    }
    var folder = doc.fullName.parent;
    var files = psdFilesIn(folder);
    var idx = -1;
    for (var i = 0; i < files.length; i++) {
        if (files[i].fsName === doc.fullName.fsName) { idx = i; break; }
    }
    if (idx < 0) {
        alert("当前文件不在该文件夹的 PSD 列表里。");
        return;
    }
    if (idx >= files.length - 1) {
        alert("已经是最后一张（共 " + files.length + " 张）。");
        return;
    }

    var oldDialogs = app.displayDialogs;
    app.displayDialogs = DialogModes.NO;
    try {
        // 先保存当前这张，再关掉
        doc.save();
    } catch (e) {
        app.displayDialogs = oldDialogs;
        alert("保存出错，已停止切换：\n" + e.message);
        return;
    }
    try {
        doc.close(SaveOptions.DONOTSAVECHANGES);
        var nextDoc = app.open(files[idx + 1]);
        applyView(nextDoc);
    } catch (e2) {
        app.displayDialogs = oldDialogs;
        alert("打开下一张出错：\n" + e2.message);
        return;
    }
    app.displayDialogs = oldDialogs;
})();
