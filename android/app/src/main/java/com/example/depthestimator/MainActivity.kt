package com.example.depthestimator

import android.content.ContentResolver
import android.content.ContentUris
import android.content.Intent
import android.content.UriPermission
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.DocumentsContract
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.documentfile.provider.DocumentFile
import androidx.lifecycle.lifecycleScope
import ai.onnxruntime.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.*
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import java.util.zip.CRC32
import java.util.zip.Deflater

class MainActivity : AppCompatActivity() {
    private lateinit var btnPick: Button
    private lateinit var btnRun: Button
    private lateinit var txtFolder: TextView
    private lateinit var txtLog: TextView
    private lateinit var spinnerModel: Spinner
    private lateinit var progress: ProgressBar

    private var baseTreeUri: Uri? = null
    private var selectedModelKey: String = "depth_anything_v1_vits14_518"

    private val pickFolderLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            )
            baseTreeUri = uri
            txtFolder.text = uri.toString()
            appendLog("Folder selected: $uri")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        btnPick = findViewById(R.id.btnPickFolder)
        btnRun = findViewById(R.id.btnRun)
        txtFolder = findViewById(R.id.txtFolder)
        txtLog = findViewById(R.id.txtLog)
        spinnerModel = findViewById(R.id.spinnerModel)
        progress = findViewById(R.id.progress)

        val modelKeys = ModelCatalog.models.map { it.key }
        spinnerModel.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modelKeys)
        spinnerModel.setSelection(modelKeys.indexOf(selectedModelKey).coerceAtLeast(0))
        spinnerModel.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: android.view.View?, position: Int, id: Long) {
                selectedModelKey = modelKeys[position]
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        btnPick.setOnClickListener { pickFolderLauncher.launch(null) }

        btnRun.setOnClickListener {
            val uri = baseTreeUri
            if (uri == null) {
                toast("Select a base folder first")
                return@setOnClickListener
            }
            lifecycleScope.launchWhenStarted {
                runPipeline(uri, selectedModelKey)
            }
        }
    }

    private suspend fun runPipeline(baseUri: Uri, modelKey: String) = withContext(Dispatchers.IO) {
        try {
            setProgressVisible(true)
            appendLog("Starting with model=$modelKey")

            val modelInfo = ModelCatalog.byKey(modelKey) ?: error("Unknown model: $modelKey")
            val modelsDir = File(filesDir, "models").apply { mkdirs() }
            val modelFile = File(modelsDir, modelInfo.fileName)
            if (!modelFile.exists()) {
                appendLog("Downloading model to ${modelFile.absolutePath}")
                downloadFile(modelInfo.url, modelFile)
                appendLog("Model downloaded")
            } else {
                appendLog("Using cached model: ${modelFile.absolutePath}")
            }

            val env = OrtEnvironment.getEnvironment()
            val sessionOptions = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                // Try NNAPI; fall back to CPU
                try {
                    addNnapi()
                    appendLog("NNAPI EP enabled")
                } catch (_: Throwable) {
                    appendLog("NNAPI not available; using CPU EP")
                }
            }
            val session = env.createSession(modelFile.absolutePath, sessionOptions)
            val inputName = session.inputNames.iterator().next()
            val inputInfo = session.inputInfo[inputName] as NodeInfo
            var inputH = modelInfo.inputHeight
            var inputW = modelInfo.inputWidth
            var layout = modelInfo.layout

            (inputInfo.info as? TensorInfo)?.let { ti ->
                val shape = ti.shape
                if (shape.size == 4) {
                    val dims = shape.map { it.toInt() }.toIntArray()
                    // detect channel index
                    val cIdx = (0..3).find { i -> dims.getOrNull(i) == 3 }
                    if (cIdx != null) layout = if (cIdx == 1) "NCHW" else if (cIdx == 3) "NHWC" else layout
                    if (layout == "NCHW") {
                        inputH = dims.getOrNull(2) ?: inputH
                        inputW = dims.getOrNull(3) ?: inputW
                    } else {
                        inputH = dims.getOrNull(1) ?: inputH
                        inputW = dims.getOrNull(2) ?: inputW
                    }
                }
            }
            appendLog("Input config: ${layout} ${inputW}x${inputH}")

            val baseDoc = DocumentFile.fromTreeUri(this@MainActivity, baseUri) ?: error("Invalid base folder")
            val imagesDir = baseDoc.findFile("images")?.takeIf { it.isDirectory }
                ?: error("'images' subfolder not found in base folder")
            val depthDir = baseDoc.findFile("depth").takeIf { it != null && it.isDirectory }
                ?: baseDoc.createDirectory("depth")
                ?: error("Cannot create 'depth' folder")
            val depth16Dir = baseDoc.findFile("depth16").takeIf { it != null && it.isDirectory }
                ?: baseDoc.createDirectory("depth16")
                ?: error("Cannot create 'depth16' folder")

            val imageFiles = imagesDir.listFiles().filter { f ->
                if (!f.isFile) return@filter false
                val name = f.name?.lowercase() ?: return@filter false
                name.endsWith(".jpg") || name.endsWith(".jpeg") || name.endsWith(".png") || name.endsWith(".bmp")
            }.sortedBy { it.name ?: "" }
            if (imageFiles.isEmpty()) {
                appendLog("No images found in images folder")
                return@withContext
            }

            progress.max = imageFiles.size
            progress.progress = 0

            for ((index, imgDoc) in imageFiles.withIndex()) {
                if (!isActive) break
                val imgName = imgDoc.name ?: "img_${index}"
                try {
                    val opened = openBitmap(contentResolver, imgDoc.uri)
                    if (opened == null) {
                        appendLog("Skip: cannot open $imgName")
                        continue
                    }
                    val (origBitmap, origW, origH) = opened

                    val inputBitmap = if (modelInfo.keepAspect) {
                        letterboxResize(origBitmap, inputW, inputH)
                    } else {
                        Bitmap.createScaledBitmap(origBitmap, inputW, inputH, true)
                    }

                    val inputTensor = preprocessToTensor(inputBitmap, layout, modelInfo.mean, modelInfo.std)

                    val outputs = session.run(mapOf(inputName to inputTensor))
                    val ov = outputs[0]
                    val (outData, outShape) = try {
                        if (ov is OnnxTensor) {
                            val shape = (ov.info as TensorInfo).shape.map { it.toInt() }
                            val buf = ov.floatBuffer
                            buf to shape
                        } else {
                            // Fallback: value may be a Java float array (e.g., float[][][])
                            val value = ov.value
                            val flat = flattenToFloatArray(value)
                            val shape = inferArrayShape(value).toList()
                            FloatBuffer.wrap(flat) to shape
                        }
                    } finally {
                        // Close individual value and result container
                        try { ov.close() } catch (_: Throwable) {}
                        try { outputs.close() } catch (_: Throwable) {}
                        try { inputTensor.close() } catch (_: Throwable) {}
                    }
                    val depthSmall = extractDepthSingleChannel(outData, outShape, layout)

                    // Normalize to 0..255
                    val (minV, maxV) = minMax(depthSmall)
                    val normalized = FloatArray(depthSmall.size) { i ->
                        val v = (depthSmall[i] - minV) / (maxV - minV + 1e-8f)
                        v.coerceIn(0f, 1f)
                    }

                    // Convert to bitmap at model size, then scale to original
                    val graySmall = grayscaleBitmapFromNormalized(normalized, inputW, inputH)
                    val grayOrig = Bitmap.createScaledBitmap(graySmall, origW, origH, true)

                    val outBase8 = imgName.substringBeforeLast('.') + "_depth.png"
                    val outDoc8 = depthDir.findFile(outBase8) ?: depthDir.createFile("image/png", outBase8)
                    if (outDoc8 == null) {
                        appendLog("Error: cannot create 8-bit output for $imgName")
                    } else {
                        saveBitmap(contentResolver, outDoc8.uri, grayOrig)
                        appendLog("Saved 8-bit depth: ${outDoc8.uri}")
                    }

                    // Save 16-bit PNG to depth16/
                    val outBase16 = imgName.substringBeforeLast('.') + "_depth16.png"
                    val outDoc16 = depth16Dir.findFile(outBase16) ?: depth16Dir.createFile("image/png", outBase16)
                    if (outDoc16 == null) {
                        appendLog("Error: cannot create 16-bit output for $imgName")
                    } else {
                        val depth16 = ShortArray(origW * origH)
                        for (i in 0 until normalized.size) {
                            val v = (normalized[i] * 65535.0f).toInt().coerceIn(0, 65535)
                            depth16[i] = v.toShort()
                        }
                        // Note: normalized is at model size; we already scaled gray to orig size for 8-bit.
                        // For 16-bit, also rescale to original size to match Python behavior.
                        val depth16Orig = resizeDepth16(depth16, inputW, inputH, origW, origH)
                        savePng16Gray(contentResolver, outDoc16.uri, origW, origH, depth16Orig)
                        appendLog("Saved 16-bit depth: ${outDoc16.uri}")
                    }

                    // resources already closed in finally above
                } catch (t: Throwable) {
                    appendLog("Error processing $imgName: ${t.message}")
                }
                withContext(Dispatchers.Main) {
                    progress.progress = index + 1
                }
            }
            appendLog("Finished processing folder")
        } catch (t: Throwable) {
            appendLog("Fatal: ${t.message}")
        } finally {
            setProgressVisible(false)
        }
    }

    private fun openBitmap(resolver: ContentResolver, uri: Uri): Triple<Bitmap, Int, Int>? {
        return resolver.openInputStream(uri)?.use { input ->
            val bitmap = BitmapFactory.decodeStream(input) ?: return null
            Triple(bitmap, bitmap.width, bitmap.height)
        }
    }

    private fun letterboxResize(src: Bitmap, targetW: Int, targetH: Int): Bitmap {
        val originalAspect = src.width.toFloat() / max(1, src.height)
        val targetAspect = targetW.toFloat() / max(1, targetH)
        val newW: Int
        val newH: Int
        if (originalAspect > targetAspect) {
            newW = targetW
            newH = (targetW / originalAspect).toInt()
        } else {
            newH = targetH
            newW = (targetH * originalAspect).toInt()
        }
        val resized = Bitmap.createScaledBitmap(src, newW, newH, true)
        val out = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(out)
        canvas.drawColor(android.graphics.Color.BLACK)
        val dx = (targetW - newW) / 2
        val dy = (targetH - newH) / 2
        canvas.drawBitmap(resized, dx.toFloat(), dy.toFloat(), null)
        return out
    }

    private fun preprocessToTensor(bitmap: Bitmap, layout: String, mean: FloatArray, std: FloatArray): OnnxTensor {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val env = OrtEnvironment.getEnvironment()
        val buffer: FloatBuffer
        val shape: LongArray
        if (layout == "NCHW") {
            buffer = FloatBuffer.allocate(1 * 3 * h * w)
            // Fill CHW
            var idxR = 0
            var idxG = h * w
            var idxB = 2 * h * w
            val arr = FloatArray(3 * h * w)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val c = pixels[y * w + x]
                    val r = ((c shr 16) and 0xFF) / 255.0f
                    val g = ((c shr 8) and 0xFF) / 255.0f
                    val b = (c and 0xFF) / 255.0f
                    arr[idxR++] = (r - mean[0]) / std[0]
                    arr[idxG++] = (g - mean[1]) / std[1]
                    arr[idxB++] = (b - mean[2]) / std[2]
                }
            }
            buffer.put(arr)
            buffer.rewind()
            shape = longArrayOf(1, 3, h.toLong(), w.toLong())
        } else { // NHWC
            buffer = FloatBuffer.allocate(1 * h * w * 3)
            val arr = FloatArray(h * w * 3)
            var idx = 0
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val c = pixels[y * w + x]
                    val r = ((c shr 16) and 0xFF) / 255.0f
                    val g = ((c shr 8) and 0xFF) / 255.0f
                    val b = (c and 0xFF) / 255.0f
                    arr[idx++] = (r - mean[0]) / std[0]
                    arr[idx++] = (g - mean[1]) / std[1]
                    arr[idx++] = (b - mean[2]) / std[2]
                }
            }
            buffer.put(arr)
            buffer.rewind()
            shape = longArrayOf(1, h.toLong(), w.toLong(), 3)
        }
        return OnnxTensor.createTensor(env, buffer, shape)
    }

    private fun flattenToFloatArray(value: Any): FloatArray {
        return when (value) {
            is FloatArray -> value
            is Array<*> -> {
                // Recursively flatten nested arrays
                val list = ArrayList<Float>()
                fun walk(v: Any?) {
                    when (v) {
                        null -> {}
                        is FloatArray -> list.addAll(v.asList())
                        is Array<*> -> v.forEach { walk(it) }
                        else -> throw IllegalArgumentException("Unsupported output element: ${v::class}")
                    }
                }
                walk(value)
                list.toFloatArray()
            }
            else -> throw IllegalArgumentException("Unsupported output type: ${value::class}")
        }
    }

    private fun inferArrayShape(value: Any): IntArray {
        fun dims(v: Any?): IntArray {
            return when (v) {
                null -> intArrayOf()
                is FloatArray -> intArrayOf(v.size)
                is Array<*> -> {
                    val size = v.size
                    val sub = if (size > 0) dims(v[0]) else intArrayOf()
                    intArrayOf(size, *sub)
                }
                else -> intArrayOf()
            }
        }
        return dims(value)
    }

    private fun extractDepthSingleChannel(buf: FloatBuffer, shape: List<Int>, layout: String): FloatArray {
        // Supported shapes: [1,1,H,W], [1,H,W,1], [1,C,H,W], [1,H,W,C], [1,H,W]
        return when (shape.size) {
            4 -> {
                val n = shape[0]
                var c = shape[1]
                var h = shape[2]
                var w = shape[3]
                if (layout == "NHWC") {
                    w = shape[2]
                    h = shape[1]
                    c = shape[3]
                }
                val hw = h * w
                val tmp = FloatArray(hw)
                val arr = FloatArray(n * c * hw)
                buf.get(arr)
                if (c == 1) {
                    // take [0,0,:,:]
                    System.arraycopy(arr, 0, tmp, 0, hw)
                } else {
                    // average channels
                    for (ci in 0 until c) {
                        val offset = ci * hw
                        for (i in 0 until hw) {
                            tmp[i] = tmp[i] + arr[offset + i]
                        }
                    }
                    val denom = c.toFloat()
                    for (i in 0 until hw) {
                        tmp[i] = tmp[i] / denom
                    }
                }
                tmp
            }
            3 -> {
                val h = shape[1]
                val w = shape[2]
                val arr = FloatArray(h * w)
                buf.get(arr)
                arr
            }
            2 -> {
                val h = shape[0]
                val w = shape[1]
                val arr = FloatArray(h * w)
                buf.get(arr)
                arr
            }
            else -> throw IllegalArgumentException("Unexpected output shape: $shape")
        }
    }

    private fun grayscaleBitmapFromNormalized(norm: FloatArray, w: Int, h: Int): Bitmap {
        val pixels = IntArray(w * h)
        for (i in norm.indices) {
            val v = (norm[i] * 255f).toInt().coerceIn(0, 255)
            val argb = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            pixels[i] = argb
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun resizeDepth16(src: ShortArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): ShortArray {
        if (srcW == dstW && srcH == dstH) return src.copyOf()
        val out = ShortArray(dstW * dstH)
        for (y in 0 until dstH) {
            val sy = y.toFloat() / (dstH - 1).coerceAtLeast(1) * (srcH - 1)
            val y0 = sy.toInt()
            val y1 = (y0 + 1).coerceAtMost(srcH - 1)
            val wy = sy - y0
            for (x in 0 until dstW) {
                val sx = x.toFloat() / (dstW - 1).coerceAtLeast(1) * (srcW - 1)
                val x0 = sx.toInt()
                val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                val wx = sx - x0

                val i00 = (y0 * srcW + x0)
                val i01 = (y0 * srcW + x1)
                val i10 = (y1 * srcW + x0)
                val i11 = (y1 * srcW + x1)

                val v00 = (src[i00].toInt() and 0xFFFF)
                val v01 = (src[i01].toInt() and 0xFFFF)
                val v10 = (src[i10].toInt() and 0xFFFF)
                val v11 = (src[i11].toInt() and 0xFFFF)

                val v0 = v00 * (1 - wx) + v01 * wx
                val v1 = v10 * (1 - wx) + v11 * wx
                val v = (v0 * (1 - wy) + v1 * wy).toInt()
                out[y * dstW + x] = v.toShort()
            }
        }
        return out
    }

    // Minimal PNG encoder for 16-bit grayscale (single channel) images
    private fun savePng16Gray(resolver: ContentResolver, uri: Uri, width: Int, height: Int, data: ShortArray) {
        resolver.openOutputStream(uri, "w")?.use { out ->
            val bos = BufferedOutputStream(out)
            // PNG signature
            bos.write(byteArrayOf(-119, 80, 78, 71, 13, 10, 26, 10))

            fun writeChunk(type: String, payload: ByteArray) {
                val len = payload.size
                bos.write(intToBytes(len))
                val typeBytes = type.toByteArray(Charsets.US_ASCII)
                bos.write(typeBytes)
                bos.write(payload)
                val crc = CRC32()
                crc.update(typeBytes)
                crc.update(payload)
                bos.write(intToBytes(crc.value.toInt()))
            }

            // IHDR
            val ihdr = ByteArrayOutputStream()
            ihdr.write(intToBytes(width))
            ihdr.write(intToBytes(height))
            ihdr.write(byteArrayOf(
                16, // bit depth 16
                0,  // color type: grayscale
                0,  // compression method
                0,  // filter method
                0   // interlace method
            ))
            writeChunk("IHDR", ihdr.toByteArray())

            // IDAT: zlib-compressed scanlines. Each scanline starts with filter byte=0.
            val raw = ByteArray((width * 2 + 1) * height)
            var p = 0
            var idx = 0
            for (y in 0 until height) {
                raw[p++] = 0 // no filter
                for (x in 0 until width) {
                    val v = data[idx++].toInt() and 0xFFFF
                    // big-endian per PNG spec
                    raw[p++] = ((v ushr 8) and 0xFF).toByte()
                    raw[p++] = (v and 0xFF).toByte()
                }
            }

            val deflater = Deflater(Deflater.DEFAULT_COMPRESSION)
            deflater.setInput(raw)
            deflater.finish()
            val comp = ByteArray(raw.size + 1024)
            val compLen = deflater.deflate(comp)
            deflater.end()
            writeChunk("IDAT", comp.copyOf(compLen))

            // IEND
            writeChunk("IEND", ByteArray(0))
            bos.flush()
        }
    }

    private fun intToBytes(v: Int): ByteArray {
        return byteArrayOf(
            ((v ushr 24) and 0xFF).toByte(),
            ((v ushr 16) and 0xFF).toByte(),
            ((v ushr 8) and 0xFF).toByte(),
            (v and 0xFF).toByte()
        )
    }

    private fun minMax(arr: FloatArray): Pair<Float, Float> {
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        for (v in arr) {
            if (v < minV) minV = v
            if (v > maxV) maxV = v
        }
        if (minV == Float.POSITIVE_INFINITY) minV = 0f
        if (maxV == Float.NEGATIVE_INFINITY) maxV = 1f
        if (maxV - minV < 1e-8f) {
            maxV = minV + 1e-8f
        }
        return minV to maxV
    }

    private fun saveBitmap(resolver: ContentResolver, uri: Uri, bitmap: Bitmap) {
        resolver.openOutputStream(uri, "w")?.use { out ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        }
    }

    private fun downloadFile(urlStr: String?, outFile: File) {
        require(!urlStr.isNullOrBlank()) { "No download URL for this model. Provide the ONNX manually." }
        val url = URL(urlStr)
        (url.openConnection() as HttpURLConnection).apply {
            connectTimeout = 15000
            readTimeout = 15000
            requestMethod = "GET"
            doInput = true
        }.let { conn ->
            conn.connect()
            if (conn.responseCode != 200) throw IOException("HTTP ${conn.responseCode}")
            conn.inputStream.use { input ->
                FileOutputStream(outFile).use { fos ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        fos.write(buf, 0, n)
                    }
                }
            }
            conn.disconnect()
        }
    }

    private fun setProgressVisible(visible: Boolean) {
        runOnUiThread {
            progress.visibility = if (visible) android.view.View.VISIBLE else android.view.View.GONE
            progress.progress = 0
        }
    }

    private fun appendLog(msg: String) {
        runOnUiThread {
            txtLog.append(msg + "\n")
        }
    }

    private fun toast(msg: String) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }
}