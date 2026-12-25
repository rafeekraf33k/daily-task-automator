# daily-task-automator

Live app: https://rafeekraf33k.github.io/daily-task-automator/

Each reminder has a date, a time and a repeat: Once, Daily, Weekdays, Weekends,
Weekly (same weekday), Monthly (same day of the month) or Yearly (same date).
A "Once" reminder fires on its date; a repeating one starts on it.

Run the tests: `node tests/sync.test.js` and `node tests/reminders.test.js`

## Looks

The app comes in 9 UI styles: Skeuomorphism, Neumorphism, Glassmorphism, Claymorphism,
Brutalism, Maximalism, Liquid Glass, Bento Grid and Spatial UI. Switch in the 🎨 Look panel, or open
one directly from [`styles/`](styles/). After changing `index.html`, run
`node scripts/build-styles.js` to update the style folders.

Live looks:

- [Skeuomorphism](https://rafeekraf33k.github.io/daily-task-automator/styles/skeuomorphism/)
- [Neumorphism](https://rafeekraf33k.github.io/daily-task-automator/styles/neumorphism/)
- [Glassmorphism](https://rafeekraf33k.github.io/daily-task-automator/styles/glassmorphism/)
- [Claymorphism](https://rafeekraf33k.github.io/daily-task-automator/styles/claymorphism/)
- [Brutalism](https://rafeekraf33k.github.io/daily-task-automator/styles/brutalism/)
- [Maximalism](https://rafeekraf33k.github.io/daily-task-automator/styles/maximalism/)
- [Liquid Glass](https://rafeekraf33k.github.io/daily-task-automator/styles/liquid-glass/)
- [Bento Grid](https://rafeekraf33k.github.io/daily-task-automator/styles/bento-grid/)
- [Spatial UI](https://rafeekraf33k.github.io/daily-task-automator/styles/spatial-ui/)

## Reminders on your phone

- **Android:** open the app in Chrome and tap **Turn on**. For the most reliable reminders, use Chrome's menu → **Add to Home screen** and open it from there.
- **iPhone:** in Safari tap **Share → Add to Home Screen**, open the app from the Home Screen, then tap **Turn on**. iPhones only allow notifications from apps added this way.
- Reminders come from the open app. If the app is fully closed, a reminder shows up as soon as you open it again, as long as it's within an hour of the time.
