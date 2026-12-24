import io

import pandas as pd
import pytest

from upi import statement as S


def table(csv, name="x.csv"):
    t = S.read_table(csv.encode(), name)
    return S.from_table(t, S.guess_columns(t.columns))


def test_hdfc_style_with_preamble_and_no_times():
    df = table("""HDFC BANK Ltd,,,,,,
Account No : 123,,,,,,
Date,Narration,Chq./Ref.No.,Value Dt,Withdrawal Amt.,Deposit Amt.,Closing Balance
01/02/26,UPI-SWIGGY-SWIGGY@YBL-YESB0000001-603212345678-UPI,603212345678,01/02/26,"1,250.50",,9000
02/02/26,UPI-RAHUL-R@OKSBI-SBIN0000001-603212345679-UPI,603212345679,02/02/26,,500.00,9500
03/02/26,UPI-SWIGGY-SWIGGY@YBL-YESB0000001-603212345680-UPI,603212345680,03/02/26,300,,9200
""")
    assert df.payee.tolist() == ["SWIGGY", "SWIGGY"]
    assert df.amount.tolist() == [1250.5, 300]
    assert df.timestamp.iloc[0] == pd.Timestamp("2026-02-01")  # day first
    assert not df.attrs["has_time"]


def test_sbi_style_narration():
    df = table("Txn Date;Description;Debit;Credit\n5 Jan 2026;UPI/DR/600512345678/ZOMATO/YESB/zomato/pay;450.00;\n"
               "6 Jan 2026;UPI/CR/600512345679/AMIT/SBIN/x/pay;;90\n")
    assert df.payee.tolist() == ["ZOMATO"] and df.amount.tolist() == [450]


def test_signed_amounts_and_datetime_newest_first():
    df = table("Date & Time,Paid To,Amount\n2026-03-04 22:10,B,-20\n2026-03-04 09:00,A,-10\n2026-03-03 09:00,Refund,+99\n")
    assert df.payee.tolist() == ["A", "B"]
    assert df.timestamp.iloc[0] == pd.Timestamp("2026-03-04 09:00")
    assert df.attrs["has_time"]


def test_type_column_and_dr_cr_suffix():
    assert table("Date,Details,Type,Amount\n01/02/2026,A,DEBIT,5\n02/02/2026,B,CREDIT,6\n").payee.tolist() == ["A"]
    assert table("Date,Details,Amount\n01/02/2026,A,5.00 Dr\n02/02/2026,B,6.00 Cr\n").payee.tolist() == ["A"]


def test_same_day_order_kept_for_newest_first_dates():
    df = table("Date,Details,Amount\n02/02/2026,third,1\n01/02/2026,second,1\n01/02/2026,first,1\n")
    assert df.payee.tolist() == ["first", "second", "third"]


def test_excel_roundtrip():
    buf = io.BytesIO()
    pd.DataFrame({"Date": [pd.Timestamp("2026-02-01 10:30")], "Payee": ["A"], "Amount": [12.5]}).to_excel(buf, index=False)
    t = S.read_table(buf.getvalue(), "s.xlsx")
    df = S.from_table(t, S.guess_columns(t.columns))
    assert df.amount.tolist() == [12.5] and df.timestamp.iloc[0].hour == 10


PHONEPE = """Transaction Statement for 9999999999
Date Transaction Details Type Amount
Feb 10, 2026 Paid to Chai Point DEBIT ₹120
09:31 am Transaction ID T2602100931
UTR No. 604112345678
Paid by XX1234
Feb 09, 2026 Received from Amit CREDIT ₹5,000
10:00 pm Transaction ID T2602092200
Feb 08, 2026 Paid to Big Bazaar DEBIT ₹1,20,000.50
12:05 pm Transaction ID T2602081205
"""
GPAY = """01 Aug, 2025 Paid to KRISHNA STORES ₹250
10:22 AM UPI Transaction ID: 521312345678
Paid by HDFC Bank 1234
02 Aug, 2025 Received from RAHUL ₹40
11:00 AM UPI Transaction ID: 521412345678
"""


def test_app_statement_text():
    df = S.parse_app_text(PHONEPE)
    assert df.payee.tolist() == ["Big Bazaar", "Chai Point"]
    assert df.amount.tolist() == [120000.5, 120]
    assert df.timestamp.iloc[1] == pd.Timestamp("2026-02-10 09:31")
    df = S.parse_app_text(GPAY)
    assert df.payee.tolist() == ["KRISHNA STORES"]
    assert df.timestamp.iloc[0] == pd.Timestamp("2025-08-01 10:22")


def test_real_pdf_file():
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for i, line in enumerate(GPAY.replace("₹", "Rs.").splitlines()):
        c.drawString(40, 800 - 16 * i, line)
    c.save()
    assert S.read_pdf(buf.getvalue()).amount.tolist() == [250]


@pytest.mark.parametrize("data,name", [(b"", "a.csv"), (b"hello\nworld", "a.csv"), (b"junk", "a.xlsx"), (b"junk", "a.pdf"),
                                       (b"Date,Details,Amount\n01/02/2026,A,0\n", "a.csv")])
def test_bad_files_give_a_readable_error(data, name):
    with pytest.raises(S.StatementError):
        if name.endswith("pdf"):
            S.read_pdf(data)
        else:
            t = S.read_table(data, name)
            S.from_table(t, S.guess_columns(t.columns))
