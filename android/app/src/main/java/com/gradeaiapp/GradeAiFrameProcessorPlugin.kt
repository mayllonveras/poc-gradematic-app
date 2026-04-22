package com.gradeaiapp

import com.mrousavy.camera.frameprocessors.Frame
import com.mrousavy.camera.frameprocessors.FrameProcessorPlugin
import com.mrousavy.camera.frameprocessors.VisionCameraProxy

class GradeAiFrameProcessorPlugin(proxy: VisionCameraProxy, options: Map<String, Any>?): FrameProcessorPlugin() {
  override fun callback(frame: Frame, params: Map<String, Any>?): Any? {
    // Aqui chamaremos o C++ via JNI futuramente.
    // Por enquanto, vamos apenas retornar um mapa básico para testar a comunicação.
    val result = mutableMapOf<String, Any>()
    result["detected"] = false
    
    // O frame contem a imagem que o OpenCV vai processar.
    // frame.image dá acesso ao ImageProxy do Android CameraX.
    
    return result
  }
}
