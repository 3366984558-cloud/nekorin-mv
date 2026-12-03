"""Rebuild fonts/NekoRinSubs-Regular.ttf: a subset of LXGW WenKai (OFL 1.1) holding every character of
taki/sound/venus-zh.srt plus the newspaper masthead.  The OFL reserves the name LXGW for modified
copies, so the subset is renamed "NekoRin Subs".
  python3 fonts/build_subset.py /path/to/LXGWWenKai-Regular.ttf   (https://github.com/lxgw/LxgwWenKai)"""
import os
import sys
from fontTools import subset
from fontTools.ttLib import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))
SRT = os.path.join(HERE, "..", "..", "..", "..", "taki", "sound", "venus-zh.srt")
EXTRA = "猫铃晨报食堂0123456789：，。？！“”‘’…—、（）《》"
src = sys.argv[1]
srt = open(SRT, encoding="utf-8").read()
chars = set(c for c in srt if not c.isascii() or c.isalnum() or c in " ,.?!:;\"'()-") | set(EXTRA)
opts = subset.Options()
opts.name_IDs = ["*"]
opts.name_languages = ["*"]
opts.layout_features = ["*"]
f = TTFont(src)
s = subset.Subsetter(opts)
s.populate(text="".join(sorted(chars)))
s.subset(f)
for rec in f["name"].names:
    if rec.nameID in (1, 4, 16, 21):
        rec.string = "NekoRin Subs"
    elif rec.nameID == 6:
        rec.string = "NekoRinSubs-Regular"
    elif rec.nameID == 3:
        rec.string = "NekoRinSubs-Regular;subset of LXGW WenKai"
    elif rec.nameID in (2, 17, 22):
        rec.string = "Regular"
f.save(os.path.join(HERE, "NekoRinSubs-Regular.ttf"))
print(len(chars), "characters")
