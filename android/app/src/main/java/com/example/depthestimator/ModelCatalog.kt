package com.example.depthestimator

data class ModelInfo(
    val key: String,
    val url: String?,
    val fileName: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val layout: String, // "NCHW" or "NHWC"
    val mean: FloatArray,
    val std: FloatArray,
    val keepAspect: Boolean
)

object ModelCatalog {
    val models: List<ModelInfo> = listOf(
        ModelInfo(
            key = "depth_anything_v1_vits14_518",
            url = "https://raw.githubusercontent.com/fabio-sim/Depth-Anything-ONNX/main/weights/depth_anything_vits14.onnx",
            fileName = "depth_anything_vits14.onnx",
            inputWidth = 518,
            inputHeight = 518,
            layout = "NCHW",
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f),
            keepAspect = false
        ),
        ModelInfo(
            key = "depth_anything_v1_vitb14_518",
            url = "https://raw.githubusercontent.com/fabio-sim/Depth-Anything-ONNX/main/weights/depth_anything_vitb14.onnx",
            fileName = "depth_anything_vitb14.onnx",
            inputWidth = 518,
            inputHeight = 518,
            layout = "NCHW",
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f),
            keepAspect = false
        ),
        ModelInfo(
            key = "depth_anything_v1_vitl14_518",
            url = "https://raw.githubusercontent.com/fabio-sim/Depth-Anything-ONNX/main/weights/depth_anything_vitl14.onnx",
            fileName = "depth_anything_vitl14.onnx",
            inputWidth = 518,
            inputHeight = 518,
            layout = "NCHW",
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f),
            keepAspect = false
        ),
        ModelInfo(
            key = "depth_anything_v2_vits_518",
            url = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx",
            fileName = "depth_anything_v2_vits.onnx",
            inputWidth = 518,
            inputHeight = 518,
            layout = "NCHW",
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f),
            keepAspect = false
        ),
        ModelInfo(
            key = "depth_anything_v2_vits_518_dynamic",
            url = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits_dynamic.onnx",
            fileName = "depth_anything_v2_vits_dynamic.onnx",
            inputWidth = 518,
            inputHeight = 518,
            layout = "NCHW",
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f),
            keepAspect = false
        )
    )

    fun byKey(key: String): ModelInfo? = models.find { it.key == key }
}