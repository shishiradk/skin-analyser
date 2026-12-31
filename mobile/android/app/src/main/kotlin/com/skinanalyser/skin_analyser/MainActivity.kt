package com.skinanalyser.skin_analyser

import android.Manifest
import android.app.NotificationManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.view.KeyEvent
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File

class MainActivity : FlutterActivity() {
    private var permissionResult: MethodChannel.Result? = null
    private var volumeChannel: MethodChannel? = null

    /** True while the camera screen is open: the volume buttons then take the photo. */
    private var volumeTakesPhoto = false

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        // Android drops every alarm when the app is force stopped, so set them again on opening.
        Reminders.scheduleAll(applicationContext)
        // A photo can be left behind if the app was closed before it was read.
        clearPhotoFiles()
        // The Dart halves are lib/camera/photo_file.dart and lib/state/progress_photos.dart.
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "skin_analyser/photos")
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "clear" -> {
                        clearPhotoFiles()
                        result.success(null)
                    }
                    // Android never puts this folder in a backup.
                    "folder" -> {
                        val folder = File(noBackupFilesDir, "progress_photos")
                        folder.mkdirs()
                        result.success(folder.path)
                    }
                    else -> result.notImplemented()
                }
            }
        // The Dart half is lib/widgets/volume_shutter.dart.
        volumeTakesPhoto = false
        volumeChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "skin_analyser/volume").apply {
            setMethodCallHandler { call, result ->
                if (call.method == "listen") {
                    volumeTakesPhoto = call.arguments == true
                    result.success(null)
                } else {
                    result.notImplemented()
                }
            }
        }
        // The Dart half is lib/state/reminders.dart.
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "skin_analyser/reminders")
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "requestPermission" -> requestNotifications(result)
                    "schedule" -> {
                        val settings = call.arguments as? Map<*, *>
                        if (settings == null) {
                            result.error("bad_arguments", "Expected a map of settings.", null)
                        } else {
                            Reminders.save(applicationContext, settings)
                            result.success(true)
                        }
                    }
                    "cancelAll" -> {
                        Reminders.clear(applicationContext)
                        result.success(true)
                    }
                    else -> result.notImplemented()
                }
            }
    }

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        val volume = event.keyCode == KeyEvent.KEYCODE_VOLUME_UP || event.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN
        if (!volume || !volumeTakesPhoto) return super.dispatchKeyEvent(event)
        // Holding the button sends repeats: one press is one photo.
        if (event.action == KeyEvent.ACTION_DOWN && event.repeatCount == 0) volumeChannel?.invokeMethod("press", null)
        return true
    }

    /** The camera and the gallery picker leave their photos in the cache; nothing else is kept there. */
    private fun clearPhotoFiles() {
        cacheDir.listFiles()?.forEach { it.deleteRecursively() }
    }

    private fun requestNotifications(result: MethodChannel.Result) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        ) {
            // Before Android 13 there is no prompt, only the switch in the phone's settings.
            val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            result.success(manager.areNotificationsEnabled())
            return
        }
        if (permissionResult != null) {
            result.error("busy", "The permission prompt is already open.", null)
            return
        }
        permissionResult = result
        requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), NOTIFICATIONS_REQUEST)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != NOTIFICATIONS_REQUEST) return
        permissionResult?.success(grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED)
        permissionResult = null
    }

    private companion object {
        const val NOTIFICATIONS_REQUEST = 4107
    }
}
