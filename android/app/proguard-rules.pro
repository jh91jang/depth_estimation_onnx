# Keep ONNX Runtime classes and prevent obfuscation issues
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**