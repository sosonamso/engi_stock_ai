"""Trading calendar and retry policy. All wall-clock decisions are made in Seoul."""
import datetime as dt

import collect

CLOSE_PROBE = dt.time(18, 0)
RETRY_DEADLINE = dt.time(10, 15)


def session(day):
    if day.year > 2027:
        raise ValueError('extend trading calendar')
    return day.weekday() < 5 and day.strftime('%Y%m%d') not in collect.CLOSED


def target(now):
    now = now.astimezone(collect.KST)
    day = now.date()
    if now.time() < CLOSE_PROBE:
        day -= dt.timedelta(days=1)
    while not session(day):
        day -= dt.timedelta(days=1)
    return day.strftime('%Y%m%d')


def overdue(day, now):
    next_day = dt.datetime.strptime(day,'%Y%m%d').date()+dt.timedelta(days=1)
    while not session(next_day):
        next_day += dt.timedelta(days=1)
    return now.astimezone(collect.KST) >= dt.datetime.combine(next_day, RETRY_DEADLINE, collect.KST)


def sessions_after(stamp, through):
    first = dt.datetime.strptime(stamp, '%Y%m%d').date() + dt.timedelta(days=1)
    return [d for d in reversed(list(collect.dates(first.strftime('%Y%m%d'), through)))
            if d not in collect.CLOSED]
