// Checks when reminders fire. Run: node tests/reminders.test.js
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const code = html.slice(html.indexOf('// ---- Reminder rules'), html.indexOf('// ---- end reminder rules'));
const { isDue, isDone, runsOn, nextOccurrence } = new Function(`${code}; return { isDue, isDone, runsOn, nextOccurrence };`)();

const fri = (h, m) => new Date(2026, 10, 20, h, m); // Friday 20 Nov 2026
const created = new Date(2026, 10, 1).getTime();
const task = extra => ({ id: created, title: 'x', time: '20:00', repeat: 'daily', ...extra });

// Fires at its minute, and up to an hour late if the phone paused the page
assert.ok(!isDue(task(), fri(19, 59)));
assert.ok(isDue(task(), fri(20, 0)));
assert.ok(isDue(task(), fri(20, 40)));
assert.ok(!isDue(task(), fri(21, 0)));

// Only once a day; a new day fires again
assert.ok(!isDue(task({ lastNotified: fri(20, 0).toISOString() }), fri(20, 5)));
assert.ok(isDue(task({ lastNotified: new Date(2026, 10, 19, 20, 0).toISOString() }), fri(20, 5)));
assert.ok(!isDue(task({ repeat: 'once', lastNotified: new Date(2026, 10, 19, 20, 0).toISOString() }), fri(20, 5)));

// Repeat days: Friday is a weekday
assert.ok(isDue(task({ repeat: 'weekdays' }), fri(20, 0)));
assert.ok(!isDue(task({ repeat: 'weekends' }), fri(20, 0)));

// A daily task ticked off yesterday is due again today; ticked today is not
assert.ok(isDue(task({ completed: true, completedOn: '2026-11-19' }), fri(20, 0)));
assert.ok(!isDue(task({ completed: true, completedOn: '2026-11-20' }), fri(20, 0)));
assert.ok(!isDone(task({ completed: true, completedOn: '2026-11-19' }), fri(9, 0)));
assert.ok(isDone(task({ repeat: 'once', completed: true }), fri(9, 0)));

// A task added after its time today waits for tomorrow
assert.ok(!isDue(task({ id: fri(20, 10).getTime() }), fri(20, 15)));

// A date: "once" fires only on that date; repeats start on it
const day = (m, d) => new Date(2026, m - 1, d);
assert.ok(isDue(task({ repeat: 'once', date: '2026-11-20' }), fri(20, 0)));
assert.ok(!isDue(task({ repeat: 'once', date: '2026-11-21' }), fri(20, 0)));
assert.ok(!isDue(task({ repeat: 'daily', date: '2026-11-21' }), fri(20, 0)));
assert.ok(isDue(task({ repeat: 'daily', date: '2026-11-20' }), fri(20, 0)));

// Weekly on the start date's weekday (20 Nov 2026 is a Friday)
const weekly = task({ repeat: 'weekly', date: '2026-11-20' });
assert.ok(runsOn(weekly, day(11, 27)) && !runsOn(weekly, day(11, 26)));

// Monthly on the same day; the 31st falls on the last day of shorter months
const monthly = task({ repeat: 'monthly', date: '2026-10-31' });
assert.ok(runsOn(monthly, day(11, 30)) && !runsOn(monthly, day(11, 29)) && runsOn(monthly, day(12, 31)));

// Yearly on the same date
const yearly = task({ repeat: 'yearly', date: '2026-03-14' });
assert.ok(runsOn(yearly, new Date(2027, 2, 14)) && !runsOn(yearly, new Date(2027, 2, 15)) && !runsOn(yearly, new Date(2026, 3, 14)));

// Next reminder: later today, else the next day it runs; a finished one-off has none
assert.strictEqual(nextOccurrence(task(), fri(19, 0)).getTime(), fri(20, 0).getTime());
assert.strictEqual(nextOccurrence(task(), fri(21, 0)).getTime(), new Date(2026, 10, 21, 20, 0).getTime());
assert.strictEqual(nextOccurrence(weekly, fri(21, 0)).getTime(), new Date(2026, 10, 27, 20, 0).getTime());
assert.strictEqual(nextOccurrence(task({ repeat: 'weekdays' }), fri(21, 0)).getTime(), new Date(2026, 10, 23, 20, 0).getTime());
assert.strictEqual(nextOccurrence(task({ repeat: 'once', date: '2026-11-20' }), fri(21, 0)), null);
assert.strictEqual(nextOccurrence(task({ completed: true, completedOn: '2026-11-20' }), fri(19, 0)).getDate(), 21);

console.log('reminder tests passed');
