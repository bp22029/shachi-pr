# LLMベースのエージェント・ベース・モデリングにおける異質な情報探索

> このリポジトリは [SakanaAI/shachi](https://github.com/SakanaAI/shachi) を基にした
> 非公式の研究用派生版です（Apache-2.0）。Sakana AIによる公式版・推奨版では
> ありません。変更範囲は [NOTICE.md](NOTICE.md) に記載しています。

**作成者:** OKAMOTO Takahiro — 芝浦工業大学大学院 修士1年・原田研究室

English: [README.md](README.md)

## 研究上の拡張

Shachiは、LLMエージェントを用いたエージェント・ベース・モデリングのための共通
インターフェースを提供します。この派生版では、同じ基盤モデルを使うエージェント
同士でも、利用できる情報探索量の分布を変えることで行動の多様性に影響を与えられる
かを調べるため、情報ボード型の逐次採用環境を追加しました。

各エージェントには、製品を選ぶ前に開ける情報セル数として探索予算 `k` を割り当て
ます。`k` はペルソナへの指示ではなくエージェント実行基盤で機械的に強制します。
これにより、モデルがプロンプト上の制約を守るかどうかと、実験条件として割り当てた
探索量を分離します。試行したツール呼び出しは、失敗や予算超過を含めて記録します。

### 実験条件

| 条件 | 探索予算 `k` | 役割 |
| --- | ---: | --- |
| A | 全員1 | 一様・低探索の基準 |
| B | 全員3 | 一様・中程度の探索 |
| B′ | 全員5 | 一様・高探索 |
| C | 各エージェントについて `{1, 2, 3, 4, 5}` から抽選 | Bと期待値を揃えた異質な探索 |

主な比較はBとCです。平均的な探索予算を揃え、エージェント間での予算分布だけを
変えています。

### 4種類の情報取得ツール

| ツール | 取得する情報 |
| --- | --- |
| `view_product(product)` | 1製品の全属性 |
| `compare_on(attribute)` | 1属性について全製品を比較した表 |
| `get_neighbour_choice(index)` | 近隣エージェントが採用した製品 |
| `get_adoption_share()` | 全製品の集計採用数 |

前半2つは私的な製品情報、後半2つは局所的・集計的な社会情報です。利用可能な
ツールはconfigで切り替えられ、エージェント実装を変更せず比較できます。

## 公開範囲

公開するのは、環境・エージェントループ・config・テスト・分析スクリプトです。
モデル出力、生のtrace、結果CSV、図、結果の解釈、研究管理文書、認証情報、人口
データは意図的に含めません。研究結果は別の研究成果物で報告します。

## 動作確認

追加したツールループと探索予算の強制は、実験データやLLMサーバなしでテストできます。

```bash
uv sync --extra dev
uv run pytest -q tests/test_budget_enforcement.py tests/test_infoboard_probe.py
```

OpenAI互換LLMサーバに対して情報ボードprobeを実行する場合:

```bash
cp .env.example .env
# .env の LLM_BASE_URL / LLM_API_KEY / LLM_MODEL を設定する
uv run scripts/main_toolprobe.py --config-name config_toolprobe llm_server=1
```

逐次採用実験では `config_adoption` を使い、ローカルの
`data/synthetic_population_with_bfi2.csv` が別途必要です。元データと生成した人口
データはGitに含めません。互換性のある入力CSVがある場合は
`scripts/build_population.py` で検証しながら結合できます。

upstreamのShachi自体の説明・インストール方法・引用情報は、英語版README下部の
「Original Shachi README」を参照してください。
