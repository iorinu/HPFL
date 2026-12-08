# 共通条件の未参加client比較runner

`experiments.matched_unseen`は、CIFAR-10上でFed-RoD LinearのBRM/ERMとHPFL shared/head/MMD-selected経路を共通条件で比較する独立実装です。元のHPFL managerとFed-RoD runnerは変更せず、公式runnerをそのまま呼び出すものでもありません。論文の完全再現や手法一般の優劣を主張しません。

## 環境

専用worktreeをcwdにし、復元済みNix Pythonを絶対pathで使います。

```sh
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
export WANDB_MODE=disabled
export PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/nix/store/7kvsxc42gswjc5v0xs47j8yxddqsrk4s-python3-3.12.12-env/bin/python3.12
```

確認済みruntimeはPython 3.12.12、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、NumPy 2.2.5、RTX 5060です。train/verifyで同じdeterministic algorithms、cuDNN deterministic/no-benchmark、TF32無効設定を使います。

## CLIと実行例

この節はCLI単体の仕様例です。実データ評価の実行手順は統合controller経由に限定し、[controller runbook](../../lab-research-log/experiments/plans/fedrod-hpfl-unseen-client-runbook.md)を参照してください。以下の個別pilot/train例は旧runner説明の履歴であり、現在の承認済み起動手順ではありません。

CPU/CUDAの合成smokeは、bundle作成から両手法の学習・評価・独立verifyまで実行します。`--rounds`はbundle targetに固定されます。

```sh
$PY -m experiments.matched_unseen.cli smoke --output /tmp/matched-unseen-smoke-cpu --device cpu --rounds 2
$PY -m experiments.matched_unseen.cli smoke --output /tmp/matched-unseen-smoke-cuda --device cuda --rounds 2
```

実データprepareはCIFAR-10を`download=False`で開き、分割manifestと初期状態をbundleに保存します。不在・不整合の場合は失敗し、ダウンロードしません。2026-12-08時点で、実験用PC（WSL）の既存データを使ったprepareとcheckは完了し、分割・初期状態・source・データ整合性に合格しています。これは学習ではありません。

```sh
$PY -m experiments.matched_unseen.cli prepare --kind real --output /data/matched/bundle --seed 0 --rounds 200 --data-root /home/iori/src/github.com/iorinu/HPFL/.local-data/cifar10
```

prepare出力の`bundle_hash`はtrusted値として別途保持し、check/train/pilot/verifyで指定します。

```sh
$PY -m experiments.matched_unseen.cli check --bundle /data/matched/bundle --bundle-hash <bundle_hash>
$PY -m experiments.matched_unseen.cli pilot --bundle /data/matched/bundle --bundle-hash <bundle_hash> --output /data/matched/pilot-fedrod --method fedrod --device cuda --max-wall-seconds 3600
$PY -m experiments.matched_unseen.cli pilot --bundle /data/matched/bundle --bundle-hash <bundle_hash> --output /data/matched/pilot-hpfl --method hpfl --device cuda --max-wall-seconds 3600
```

pilotはbundle scheduleの先頭3 roundに固定し、train-participating clientsのtestだけを評価します。実データpilot/本番trainは未開始です。pilotの結果にはphase別実測時間とsample countsを記録し、ETAは統合controllerが計算します。

承認後の本番trainはbundle target（realは200 round）を短縮できず、各methodは別の新規run pathに出力します。

```sh
$PY -m experiments.matched_unseen.cli train --bundle /data/matched/bundle --bundle-hash <bundle_hash> --output /data/matched/fedrod --method fedrod --device cuda --max-wall-seconds 86400
$PY -m experiments.matched_unseen.cli verify --bundle /data/matched/bundle --bundle-hash <bundle_hash> --run /data/matched/fedrod --device cuda
```

`hpfl`も別run pathで同様に実行します。`verify`はtrainの後に**別CLI process**として実行してください。

## 固定条件と監査範囲

- Noiseなし: config/artifactに`noise_on_feat=False`、`noise_on_test_feat=False`、`kappa=0`。
- HPFL forkのResNet18 (`model_out_feature=True`, `last`) を共通sharedモデルとして使用し、初期shared state/buffersを一度作ってbundle hashで固定します。
- CIFAR10公式train/testを混ぜず、Dirichlet alpha 0.1のclass別client確率を共通適用します。largest-remainder、seed、indices/counts、accepted attemptを保存します。checkでindices全coverage、クラス数、再生成partition/schedule、dataset hashesを照合します。
- check後にtrain/verifyが開いた実dataset配列そのもののimage/label fingerprintを検証します。train augmentation/evaluationが同じtrain image/label source objectを共有することも確認し、検証した同一objectを学習・評価で使います。検証用の再openはしません。合成datasetは既存のseeded `TensorImages`生成規則とsplit/label hashを監査します。
- Bundle source fingerprintsにはnew runtime module、`flake.nix`/`flake.lock`、再利用ResNet/MMD、Fed-RoD lossとhead初期化根拠のpath/SHAを記録します。Fed-RoDの比較元HEADは`9355d9b9b7eff92299e696d322f3615215123063`に固定します。新runnerは準備検証時点では未コミットのsourceをファイルhashで固定しました。公開revisionはGit履歴を参照します。
- Fed-RoD Pは再利用sourceの`models.py`と同じ`Normal(0,0.01)`/bias 0でclientごとに初期化し、CPU/CUDA RNG stateをrestoreします。trainingではsource `balanced_softmax_loss`と`personal_loss`を実際に呼びます。
- HPFL headはfinal shared classifierをcopyし、client taskseedをPython/NumPy/torchへ適用して`train_aug`で1 epoch SGD学習します。backbone/BNはeval+no-gradで固定します。markerだけは`train_eval` transformを使い、全参加train samplesを保持します。
- Shared/head logits、loss、gradient、update、aggregate、保存対象tensorとmarkerはfinite-checkします。invalid値があればrunはfailed、final artifactは残しません。Fed-RoDにはMMD経路がありません。
- MMDは元の`utils/mmd_loss.py:MMDLoss`をCPUでそのまま使います。selector APIはfeaturesとmarkerだけを受け取り、全16 markerとのscoreを必須とし、全scoreをfinite-checkします。候補ごとのbandwidth挙動とtie-breakは変更しません。
- 予測結果はroute/client/fixed test orderのcanonical SHA-256をartifact/resultに記録し、verifyが別processで再計算します。verifyはMMDの全16 score、window連続coverage、128 windowと端数、per-client件数/正解数/accuracyも独立照合します。

## 保存・resource・再開性

Run pathは既存時に拒否します。`completion.json`, `config.json`, `manifest.json`, `metrics.jsonl`, `result.json`を保存し、すべての学習・評価が終わってから`final-model.pt`をatomic no-clobberで公開します。verify成功後のみ`verification.json`と`verified`状態を記録します。時間切れは`interrupted`、その他catchable failureは`failed`でfinalを残しません。

Round単位でshared model stateをGPU上のstreaming accumulatorへ逐次加算し、参加8 client分のmodel snapshotを保持しません。学習中checkpointはなく、**resumeは保証しません**。進捗にはround/client/count/loss/elapsed、process peak RSSを記録し、CUDA memory値はGPU時のみ数値、CPU時はnullです。shared/head/marker/evaluation/publicationの時間はCUDA synchronizeを含みます。MMDはCPU既定であり、近似・sampling・marker圧縮はしません。

## 起動準備・最終検証（2026-12-08）

controllerはNativeへ統合済みです。readiness証跡の `ready.json` は `prepared_not_launched`、実データpilot/mainは未起動です。統合後controller/CLI testsは36 passed、非学習bundle checkとsource snapshot/hash照合は成功し、`final-review.json` はpass（blockersなし）です。準備完了は実データ評価の完走を保証せず、精度・実寸ETA・peak memoryは未測定です。pilotとmainはそれぞれ別途明示承認が必要で、準備検証時点では未コミットのsourceをファイルhashで固定していました。公開revisionはGit履歴を参照します。

## TDD・確認記録（controller統合前の本体検証）

- fingerprint regression testの先行実行は`validate_dataset_fingerprints`未実装でimport RED。その後、NumPy fixtureで配列・label差し替え/変更の拒否、train/eval共有元の一致をGREENで確認しました。P初期化RNG復元、BRM+detach ERM勾配、head更新/augmentation path/shared不変、marker eval path、NaN/Inf、window score数/gap/端数、予測fingerprint改変拒否も通過しています。
- `pytest tests -q`: **189 passed, 75 warnings**。`py_compile experiments/matched_unseen/*.py tests/test_matched_unseen_*.py`も成功。
- Repository全体の`pytest -q`は既存の`experiments/standalone/test_decimal.py`でTypeError、`model/cv/test_cnn.py`で未導入`ptflops`によるcollection error。今回追加したrunner外です。
- Fresh synthetic 2-round lifecycleをCPU/CUDAそれぞれで実行。両方でFed-RoD/HPFLが別process reload後`verified`となり、predictions fingerprint一致、HPFL MMD再計算も成功しました。実出力は`/tmp/matched-unseen-20261207-qHjREMCG/data-source-final-{cpu,cuda}`です。

実データprepareと統合後checkは完了しています。controller統合前の本体検証189 testsおよびsynthetic検証4件は上記のとおり履歴として記録しています。これらは統合後の36 controller/CLI testsと重複するため合算しません。実データpilot/trainは未開始で、noise-free条件と共通runner実装以外の科学的評価を行ったものではありません。

このsynthetic validationは実データpilot/本実験の承認・実施を意味しません。最終証跡は、実験用PC（WSL）の `/home/iori/src/github.com/iorinu/HPFL-unseen-comparison-20261207/.local-experiments/matched-unseen-20261208-yx5G3E4z/readiness-X2LqBNMO/` にあります。controllerはmain時に検証・記録済みpilotがなければgateで拒否し、自動起動しません。
