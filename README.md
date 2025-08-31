## 使い方
### テキストの文字起こしだけ
```
python3 start-moziokoshi.py
```

タイムスタンプ付き（srt）
```
python3 start-moziokoshi.py -o srt
```


両方（txt, srt）
```
python3 start-moziokoshi.py -o txt, srt
```


出力 → YYYYMMDD-HH_MM.txt, YYYYMMDD-HH_MM.srt

### 話者分離ON
```
export HF_TOKEN=hf_XXXXXXXXXXXXXXXXXXXX
python3 start-moziokoshi.py --diarize
```

追加出力 → YYYYMMDD-HH_MM_diarized.txt