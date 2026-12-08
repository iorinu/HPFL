# 共通未参加比較 controller

このcontrollerは、固定bundleを使うFed-RoD → HPFLの逐次実行、独立verify、fail-closed安全停止、実行結果の記録を行います。科学的な学習処理自体は `experiments.matched_unseen.cli` に委譲します。controllerは標準ライブラリのみです。

## readiness状況

実験は未実施です。pilotおよび本実験は別途承認後に、Nix Pythonと共通bundleを使って実行します。ここでいうreadyは静的検査とfixture検証の意味であり、実データでの所要時間・精度・全工程の実測は未測定です。

## 起動契約

```text
python tools/run_matched_unseen_pair.py \
  --stage pilot|main --python /absolute/path/python \
  --worktree /absolute/path/runner --bundle /absolute/path/bundle \
  --expected-bundle-hash <trusted-64-hex> --output /new/batch \
  --records-root /path/to/lab-research-log [--eta-report /path/to/eta.json] \
  [--max-wall-seconds 28800]
```

`--output`と各native run directoryは既存なら拒否します。bundleはtrusted hash/固定条件に加えて `dataset_kind=real` を要求します。`main`には両pilotのnative completion/verification/resultと研究記録readback、pilot batch-summaryが整合するETA JSONが必要で、同じbundle hash/source identity、総予測21600秒以下を満たさない場合は起動しません。pilotはrecord readback後にETAを作成し、mainを自動起動しません。

各native train/pilotとverifyには `--bundle-hash <trusted>` を渡します。verifyには現行CLI契約どおり `--run <runpath>` を使います。train/pilotには既定3round/target200の固定設定を委譲し、不要な `--rounds` は渡しません。実exit codeに加えcompletion/verification/resultのstatus、method、round数、target、bundle identityを照合します。

## 安全性・記録

- 子プロセスは独立session/process groupで起動し、deadline・資源guard失敗・SIGINT/SIGTERM時に所有groupだけTERM→bounded wait→KILLし、survivorを確認します。他プロセスは停止しません。
- 起動時と15秒間隔でWindows `Win32_OperatingSystem` のFreePhysicalMemory/FreeVirtualMemory（KiB）と全GPUのnvidia-smi値を記録します。初期RAM各2GiB、pilot GPU free 2GiB、main GPU freeはETA pilot peak+512MiBを要求します。取得不能値をゼロ扱いしません。
- `events.jsonl` はcommand、cwd、PID/start identity、時刻、exitを記録し、stdout/stderrは実行ごとのログに分離します。環境全体は記録しません。
- 実験用PC（WSL）に記録される数値は実JSONからの要約に限定し、weights・全ログ・prediction列は研究repoへ複製しません。run記録は日本語で、原著とrunner実装、未参加と未知domain/class、pilotとfull試行を区別します。
- 研究repoへの記録機能はcontrollerを実際に運用する際に使います。本開発のfixtureテストは一時directoryだけを使い、実研究repoを変更しません。

## ETAの解釈

pilotの3 roundから初回warmupを除いたroundのsample比例/128-batch-step比例の遅い方でtarget scheduleを投影します。HPFL head/marker等の固定phaseは測定値を加算し、evaluationとMMD selectionは非重複phaseとしてseen16/all20の同じ明示ratioでそれぞれ投影します（Fed-RoDのMMD nullは非適用として0秒）。independent verifyもtest partitionのwindow数・sample数の大きい比で投影します。未知phase keyは保持し、method別必須phaseの欠落、NaN・不正値・未計測verify時間は拒否します。25%余裕（最低10分）と記録用5分を加えた値がmain総時間予測です。

## テスト

指定Nix Pythonでfixtureだけを実行します。

```text
/nix/store/7kvsxc42gswjc5v0xs47j8yxddqsrk4s-python3-3.12.12-env/bin/python3.12 -m pytest -q tests/test_matched_unseen_controller.py
```

fixtureはchild argv、ETA計算と不正値、trusted hash/target/時間gate、real dataset条件、Windows KiB threshold、初回query失敗、no-clobber、ledger複数table/相対link、所有process group停止を検査します。研究データ・GPU・学習backendは呼びません。

## 制約

controllerはホスト停止・SIGKILL後の完了記録を保証しません。Pythonのsignal処理は実行中のmain threadでのみ安全に処理でき、子group terminationを試みてもOS応答不能時のsurvivor不存在を数学的には保証できません。現native manifestにはsource closureが確定している必要があり、native CLI/API変更時は再監査してください。研究repoの書込許可がない環境では`--records-root`をfixtureに限定してください。
