import string
import functools
import calendar

months = list(map(lambda s: s.lower(), calendar.month_name[1:]))

for char in string.ascii_lowercase:
    reply = functools.reduce(lambda acc, curr: (f'{f'{acc}, ' if len(acc) > 0 else ''}{curr.capitalize()}' if char in curr else acc), months, "")
    print(f'"Which months have the letter \'{char}\'?","{reply if len(reply) > 0 else "None."}"')

for char in string.ascii_lowercase:
    print(f'"How many months have the letter \'{char}\'?","{functools.reduce(lambda acc, curr: acc + (1 if char in curr else 0), months, 0)}"')