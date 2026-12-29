package com.skinanalyser.skin_analyser

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.os.Build
import java.util.Calendar

/** [key] is the prefix of the setting names and the alarm's action. [text] never mentions a scan result. */
internal enum class Reminder(val key: String, val text: String) {
    MORNING("morning", "Time for your morning routine."),
    NIGHT("night", "Time for your night routine."),
    WEEKLY("weekly", "Time for your weekly scan."),
    WATER("water", "Time for a glass of water."),
}

/** Sets one alarm per reminder, for its next time only. Each alarm sets the one after it. */
internal object Reminders {
    private const val CHANNEL_ID = "reminders"

    // Android's shortest window for an alarm that needs no exact-alarm permission.
    private const val WINDOW_MS = 10 * 60 * 1000L

    /** Keeps a copy of the settings from Dart, so alarms can be set after a restart without Flutter. */
    fun save(context: Context, settings: Map<*, *>) {
        val edit = prefs(context).edit().clear()
        for ((key, value) in settings) {
            if (key !is String) continue
            when (value) {
                is Boolean -> edit.putBoolean(key, value)
                is Int -> edit.putInt(key, value)
            }
        }
        edit.apply()
        scheduleAll(context)
    }

    fun clear(context: Context) {
        prefs(context).edit().clear().apply()
        scheduleAll(context) // everything is off now, so this cancels every alarm
        val manager = notifications(context)
        Reminder.entries.forEach { manager.cancel(it.ordinal) }
    }

    fun scheduleAll(context: Context) {
        Reminder.entries.forEach { schedule(context, it) }
    }

    fun schedule(context: Context, reminder: Reminder) {
        val alarms = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        val fire = PendingIntent.getBroadcast(
            context,
            0,
            Intent(context, ReminderReceiver::class.java).setAction(reminder.key),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val at = nextTime(context, reminder)
        if (at == null) {
            alarms.cancel(fire)
        } else {
            alarms.setWindow(AlarmManager.RTC_WAKEUP, at, WINDOW_MS, fire)
        }
    }

    fun isOn(context: Context, reminder: Reminder): Boolean = prefs(context).getBoolean("${reminder.key}On", false)

    fun show(context: Context, reminder: Reminder) {
        val manager = notifications(context)
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "Reminders", NotificationManager.IMPORTANCE_DEFAULT),
            )
            Notification.Builder(context, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(context)
        }
        // The same intent as the launcher icon, so an open app comes back as it was left.
        val open = Intent(context, MainActivity::class.java)
            .setAction(Intent.ACTION_MAIN)
            .addCategory(Intent.CATEGORY_LAUNCHER)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val notification = builder
            .setSmallIcon(R.drawable.ic_notification)
            .setContentTitle(reminder.text)
            .setContentIntent(PendingIntent.getActivity(context, 0, open, PendingIntent.FLAG_IMMUTABLE))
            .setAutoCancel(true)
            .build()
        manager.notify(reminder.ordinal, notification)
    }

    /** The next time in the phone's current time zone, or null when the reminder is off. */
    private fun nextTime(context: Context, reminder: Reminder): Long? {
        if (!isOn(context, reminder)) return null
        val saved = prefs(context)
        val minutes = when (reminder) {
            Reminder.WATER -> (saved.getInt("waterStart", 9)..saved.getInt("waterEnd", 21) step 2).map { it * 60 }
            else -> listOf(saved.getInt("${reminder.key}At", 0))
        }
        // Dart counts Monday as 1 and Sunday as 7; Calendar counts Sunday as 1 and Saturday as 7.
        val weekday = if (reminder == Reminder.WEEKLY) saved.getInt("weeklyDay", 7) % 7 + 1 else null
        val now = Calendar.getInstance()
        for (daysAhead in 0..7) {
            for (minute in minutes) {
                val at = now.clone() as Calendar
                at.add(Calendar.DAY_OF_YEAR, daysAhead)
                at.set(Calendar.HOUR_OF_DAY, minute / 60)
                at.set(Calendar.MINUTE, minute % 60)
                at.set(Calendar.SECOND, 0)
                at.set(Calendar.MILLISECOND, 0)
                val rightDay = weekday == null || at.get(Calendar.DAY_OF_WEEK) == weekday
                if (rightDay && at.timeInMillis > now.timeInMillis) return at.timeInMillis
            }
        }
        return null
    }

    private fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences("reminders", Context.MODE_PRIVATE)

    private fun notifications(context: Context): NotificationManager =
        context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
}

/** Shows a reminder when its alarm goes off, then sets the next one. */
class ReminderReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val reminder = Reminder.entries.firstOrNull { it.key == intent.action } ?: return
        if (Reminders.isOn(context, reminder)) Reminders.show(context, reminder)
        Reminders.schedule(context, reminder)
    }
}

/** Alarms do not survive a restart, and are set for the old time zone after a trip. */
class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        when (intent.action) {
            Intent.ACTION_BOOT_COMPLETED,
            Intent.ACTION_MY_PACKAGE_REPLACED,
            Intent.ACTION_TIMEZONE_CHANGED,
            -> Reminders.scheduleAll(context)
        }
    }
}
