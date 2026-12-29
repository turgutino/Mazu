# Mazu — プロジェクトの決定事項を覚えておく AI コーディングエージェント

[English](README.md) · [简体中文](README.zh-CN.md) · **日本語**

Mazu はターミナルで動作し、プロジェクトの記憶を `.mazu/` に保存します。Git のチェックポイントを使ってコードと記憶をまとめて復元でき、モデルの利用料金の目安も確認できます。現在はアルファ版で、MIT ライセンスで公開されています。

## ロールバックを試す

Python 3.11 以上と Git が必要です。Git のコミットに使う名前とメールアドレスをあらかじめ設定してください。ここでは**新しい練習用フォルダー**を作ります。モデルの呼び出しも API キーも不要です。

```bash
python -m pip install "mazu[openai]"
mkdir mazu-demo
cd mazu-demo
mazu init
python -c "from pathlib import Path; Path('hello.py').write_text('print(42)')"
mazu checkpoint
```

`Checkpoint cp_000001 saved` と表示されたら、ファイルを変更して差分を確認します。

```bash
python -c "from pathlib import Path; Path('hello.py').write_text('print(0)')"
mazu checkpoint diff
mazu rollback
python hello.py
```

差分に `hello.py` が表示されていることを確認します。練習用フォルダーでのみ `y` と入力して復元してください。最後のコマンドで再び `42` と表示されます。ロールバックすると未コミットの変更が破棄され、Git の管理外のファイルが削除されることがあります。実際のプロジェクトでは事前にバックアップを取ってください。

## モデルを選ぶ

**ローカルモデル**を使う場合は、ツール呼び出しに対応したモデルサーバーを起動し、`MODEL_ID` をサーバー上のモデル名に置き換えます。LM Studio の既定の接続先は `http://localhost:1234/v1` です。

```bash
mazu chat --model local:MODEL_ID
```

Ollama を使う場合は次のように接続先を設定します。この設定は保存され、すべてのプロジェクトに適用されます。`mazu config unset local_base_url` で既定値に戻せます。環境変数 `MAZU_LOCAL_BASE_URL` が設定されている場合はそちらが優先されます。

```bash
mazu config set local_base_url http://localhost:11434/v1
mazu chat --model local:MODEL_ID
```

**クラウドモデル**を使う例です。`mazu setup` で DeepSeek を選び、入力内容が表示されないプロンプトで API キーを入力します。キーは `~/.mazu/config.toml` に保存されます。プロンプトとリクエストに含まれるプロジェクト情報は外部サービスに送信されます。キーの検証やチャットには料金がかかる場合があります。

```bash
mazu chat --model deepseek:deepseek-chat --max-cost 0.50
```

利用料金は概算です。上限は呼び出しの後に確認するため、設定額を超える場合があります。料金情報のないモデルには上限を適用できません。

## 別のセッションで記憶を確認する

「このプロジェクトの結合テストには PostgreSQL を使うと覚えておいて」と依頼します。保存を確認したら `/checkpoint` を入力します。新しいセッションを開き、結合テストに使うデータベースを尋ねてみてください。プロジェクト内で `mazu memory list` を実行すると保存した記憶を、`mazu timeline` ではチェックポイントを確認できます。

## 安全上の注意と制限

コマンドの拒否リストにはサンドボックスのような隔離機能はありません。スキルは現在のユーザー権限で Python コードを実行します。`--allow-shell` や無人実行を使う際は、機密情報や API キー・秘密鍵を含まない隔離環境で作業してください。

英語の資料：[コマンド一覧](README.md#commands) · [安全上の注意](README.md#safety-model) · [既知の制限](README.md#known-limitations) · [復元の実例](docs/demo.md)

この入門ガイドは英語版 [092b078](https://github.com/turgutino/Mazu/blob/092b078/README.md) を基にしています。
