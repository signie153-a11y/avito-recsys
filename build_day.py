from pathlib import Path
import sys
day_no=int(sys.argv[1])
assert 21<=day_no<=28
for file in ['train25.py','features25.py']:
    code=Path(file).read_text(encoding="utf-8-sig").replace("days_back=4",f"days_back={29-day_no}").replace("cut=-4*",f"cut=-{29-day_no}*").replace("data/d25_",f"data/d{day_no}_").replace("train_day25",f"train_day{day_no}").replace("train_example.csv",f"train_example{day_no}.csv")
    exec(compile(code,file,'exec'),{})
