# タニシ行動トラッキング

動画からタニシ候補を検出し、個体ごとの2D軌跡、移動特徴、行動ラベルをSQLiteに保存するPythonアプリケーションです。フレーム時刻、px/mm単位の座標、向きも記録し、軌跡の動画重畳、ヒートマップ、行動タイムライン、CSV/NPZデータセット出力に対応します。

## セットアップ

Python 3.10以降を用意して、プロジェクトルートで実行します。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Parquet出力を使う場合は追加で `python -m pip install pyarrow` を実行してください。SQLiteは標準ライブラリを利用し、DBファイルは既定で `snail_tracking.sqlite3` です。

## 基本操作

```powershell
# 検出・ID追跡して軌跡を保存。--px-per-mm は撮影系に合わせる
python cli.py track .\data\snails.mp4 --px-per-mm 4.2 --tank-width-mm 300 --tank-height-mm 200 --notes "north tank" --db .\data\tracking.sqlite3

# 行動ラベルと個体ごとのサマリーを計算
python cli.py analyze 1 --resting-speed 0.02 --active-speed 0.20 --db .\data\tracking.sqlite3

# 元動画に直近100フレームの軌跡等を重ねてMP4保存
python cli.py render 1 --output .\output\tracked.mp4 --db .\data\tracking.sqlite3

# 画像出力と学習データ（ラベルy、特徴量X）出力
python cli.py plots 1 --output-dir .\output\plots --db .\data\tracking.sqlite3
python cli.py export-dataset 1 --output .\output\training.csv --db .\data\tracking.sqlite3
python cli.py export-dataset 1 --output .\output\training.npz --db .\data\tracking.sqlite3
python cli.py export-dataset 1 --output .\output\training.parquet --db .\data\tracking.sqlite3
```

`track` が表示する `experiment_id` を後続コマンドに指定します。`analyze` は `resting`、`slow_search`、`active_move`、`boundary_stay` をルールベースで付与し、距離・速度・静止率・凸包面積・MSD・占有グリッド・旋回分布を記録します。速度単位は mm/s、距離は mm です。追跡器と検出器は `BaseTracker` / `BaseDetector` を継承して置き換えられます。

SQLiteのスキーマはバージョン2です。以前のDBを開くと列を自動追加し、既存のフレーム番号とpx座標から時刻・座標単位を補完します。実験には任意でタンク幅・高さ・奥行き（mm）と備考を保存できます。

## 撮影・調整のヒント

- カメラを固定し、照明を一定にして、容器外の反射や水面のきらめきを抑えます。偏光フィルターや拡散照明、黒い均一な背景も有効です。
- 水草や底砂が動くと背景差分が対象として検出されることがあります。背景差分のウォームアップ時間を設け、`--min-area` / `--max-area` をタニシの投影面積に合わせます。低速個体が背景に吸収されないよう学習率は低めの初期値です。照明変化に追従させる場合は `TrackingConfig.background_learning_rate`、`foreground_threshold`、`morphology_kernel` を調整します。
- 個体の見かけの移動量に対し `--max-match-distance` を設定します。値が小さすぎるとIDが途切れ、大きすぎると近接個体間でIDが入れ替わりやすくなります。遮蔽補間は `--max-missing-frames` で短い欠損に限定してください。
- 既知の長さを画面上で測り、px/mmを校正してから `--px-per-mm` に指定します。`--resting-speed` と `--active-speed` は実動画の座標ノイズと観察した移動速度に合わせて設定します。初期値は仮値で、種・撮影条件ごとの検証が必要です。
- 標準検出はMOG2前景差分と輪郭重心であり、重なった個体を確実に分離するものではありません。学習済みモデルが必要な場合は検出器/追跡器を差し替えてください。

## テスト

```powershell
python -m unittest discover -s tests -v
```
