/* values.h - strict readings of values written in a text, ported from Liquid's parsing.py (d1-2B):
 * a number with its currency, percent sign, grouping and scale word, a date in several languages
 * and numeric orders. No arithmetic, unit conversion or invented date component: a writing that
 * does not settle one value reads as nothing. */
#ifndef PITHOS_VALUES_H
#define PITHOS_VALUES_H

/* The magnitude written in text[0..n): 1 and the number in out (an integer's digits, else Python's
 * repr of the float), 0 when the writing does not settle one value. context is the document the
 * text was read from (its other numbers and currencies settle the decimal mark), unit the unit the
 * question names (or NULL). */
int value_number(const char *text, int n, const char *context, int cn, const char *unit, char *out, int outlen);

/* An explicitly written percent sign or currency marker of text[0..n) (a currency's own spelling,
 * a sign stays a sign) into out: 1, or 0 when none or several are written. */
int value_unit(const char *text, int n, char *out, int outlen);

/* The date (or date and time) text[0..n) writes, as ISO 8601: 1 and the value in out, 0 when it is
 * no date or its day and month order is unsettled (*ambiguous then set). */
int value_date(const char *text, int n, const char *context, int cn, char *out, int outlen, int *ambiguous);

/* Python's repr of a float (the shortest text that reads back as v: 0.5, 12.0, 1e-05). */
void value_repr(double v, char *out, int outlen);

#endif
