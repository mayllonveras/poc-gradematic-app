package com.gradeaiapp

import android.util.Log
import com.mrousavy.camera.frameprocessors.Frame
import com.mrousavy.camera.frameprocessors.FrameProcessorPlugin
import com.mrousavy.camera.frameprocessors.VisionCameraProxy
import java.nio.ByteBuffer

class GradeAiFrameProcessorPlugin(proxy: VisionCameraProxy, options: Map<String, Any>?): FrameProcessorPlugin() {
  
  init {
    try {
      System.loadLibrary("GradeAiFrameProcessor")
    } catch (e: Exception) {
      Log.e("GradeAiNative", "Falha ao carregar biblioteca nativa: ${e.message}")
    }
  }

  private external fun nativeScanGrade(
    frameBuffer: ByteBuffer,
    width: Int,
    height: Int,
    rowStride: Int,
    numQuestions: Int,
    scanSession: Int
  ): Map<String, Any>?

  override fun callback(frame: Frame, params: Map<String, Any>?): Any? {
    try {
        val imageProxy = frame.image
        val planes = imageProxy.planes
        if (planes.isEmpty()) return null

        val buffer = planes[0].buffer
        val width = imageProxy.width
        val height = imageProxy.height
        val rowStride = planes[0].rowStride
        val numQuestions = (params?.get("numQuestions") as? Number)?.toInt() ?: 10
        val scanSession = (params?.get("scanSession") as? Number)?.toInt() ?: 0

        return nativeScanGrade(buffer, width, height, rowStride, numQuestions, scanSession)
    } catch (e: Exception) {
        Log.e("GradeAiNative", "Erro no Frame Processor: ${e.message}")
        return null
    }
  }
}
