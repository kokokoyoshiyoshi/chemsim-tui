# 熱交換器の概略設計・性能計算

`chemsim.heat_exchanger` で、単相流体の熱交換器を Python から計算できます。入力は定常状態の流量、一定の比熱、入口温度、総括伝熱係数です。外部への熱損失はゼロと仮定します。

| 計算 | 入力 | 主な出力 |
| --- | --- | --- |
| `size_heat_exchanger`（LMTD 法） | 目標熱負荷 [W] | 必要伝熱面積 [m²]、出口温度 [K] |
| `rate_heat_exchanger`（ε–NTU 法） | 既設伝熱面積 [m²] | 熱負荷 [W]、出口温度 [K] |

どちらも総括伝熱係数 [W/(m²·K)]、UA [W/K]、対数平均温度差 [K]、最小端温度差 [K] を返します。流れは既定で向流（`counterflow`）です。並流には `flow="parallel"` を指定します。

## 計算例

120 °C の高温流体から 20 °C の低温流体へ 120 kW を移す例です。設定した清浄時の総括伝熱係数と汚れ抵抗は、同じ伝熱面積基準で入力します。

```python
from chemsim.heat_exchanger import SensibleStream, rate_heat_exchanger, size_heat_exchanger

hot = SensibleStream(inlet_K=393.15, mass_flow_kg_s=1.0, cp_J_kgK=4000)
cold = SensibleStream(inlet_K=293.15, mass_flow_kg_s=1.5, cp_J_kgK=4000)
conditions = {
    "u_clean_W_m2K": 800.0,
    "fouling_hot_m2K_W": 0.00030,
    "fouling_cold_m2K_W": 0.00045,
}

design = size_heat_exchanger(hot, cold, duty_W=120_000, **conditions)
rating = rate_heat_exchanger(hot, cold, area_m2=design.area_m2, **conditions)

print(f"{design.area_m2:.3f} m², {rating.duty_W / 1000:.1f} kW")
print(f"{rating.hot_outlet_K - 273.15:.1f} °C, {rating.cold_outlet_K - 273.15:.1f} °C")
```

| 結果 | 値 |
| --- | ---: |
| 汚れ込みの総括伝熱係数 | 500 W/(m²·K) |
| 必要伝熱面積 | 3.205 m² |
| 熱負荷 | 120.0 kW |
| 高温側 / 低温側出口 | 90.0 °C / 40.0 °C |
| 最小端温度差 | 70.0 K |

## 適用範囲

- 正の熱負荷を指定したとき、いずれかの端温度差がゼロ以下になる条件は `ValueError` になります。
- 対象は一定比熱・一定総括伝熱係数の単相熱設計です。多管程・直交流の伝熱補正と機械強度は別途計算します。相変化を含む向流のフローシート計算には `chemsim.units.HeatExchanger` を使えます。
- 計算式の参照先は [A Heat Transfer Textbook, 6th ed., Chapter 3](https://bpb-us-e1.wpmucdn.com/sites.mit.edu/dist/6/1810/files/2024/04/AHTTv600.pdf#page=125)。

## 管側の圧力損失と追加ポンプ動力

フローシート JSON の `HeatExchanger` の `params` に次の設定を追加します。値は説明用です。

```json
{
  "dP_hot": 0,
  "tube_side": {
    "side": "hot",
    "geometry": {
      "inner_diameter_m": 0.020,
      "tube_length_m": 5.0,
      "tubes_per_pass": 30,
      "passes": 2
    },
    "viscosity_Pa_s": 0.002,
    "pump_efficiency": 0.75
  }
}
```

- `tube_length_m` は一管程の長さ、`tubes_per_pass` は一管程内の並列管本数です。`roughness_m` と全管程合計の `minor_loss_coefficient` は指定がなければゼロです。
- 管側は `hot` または `cold` の片側です。同じ側の固定圧損 `dP_hot` または `dP_cold` はゼロにします。密度と流量は入口液の状態、粘度は指定値を使います。
- 管側は単相液体を想定します。シェル側圧損、標高差、二相流圧損はこのモデルの適用範囲外です。管程数は水力計算に使い、熱計算には既存の向流モデルを使います。
- 結果 JSON と監査レポートに熱回収量、必要面積、管側圧損、圧損を補う追加ポンプ軸動力を出力します。ポンプ軸動力の見積もりは、フローシート内のポンプの消費動力と別に表示します。
- 圧損モデルは Darcy–Weisbach 式と局部損失係数を用います。[NCEES FE Reference Handbook の流体力学章](https://faculty.tcc.edu/PGordy/EGR120/FE_Ref_9.2.Web_.pdf#page=108)

### 外部測定 CSV で圧損係数をフィットする

同じ機器の正の流量と圧損を持つ測定点を2点以上用意します。CSV の必須列を以下に示します。

```csv
mass_flow_kg_s,density_kg_m3,viscosity_Pa_s,pressure_drop_Pa
```

上の設定から `geometry` の中身を `.local/hx_geometry.json` に保存し、実測 CSV と一緒に指定します。

```bash
uv run python -m chemsim.fitting.hx_pressure_drop \
  --csv .local/hx_measurements.csv \
  --geometry .local/hx_geometry.json \
  --output .local/hx_fit.json
```

出力 JSON の補正係数 `pressure_drop_multiplier` を `tube_side` に設定すると、同じ圧損モデルで使えます。フィットは Pa 単位の残差の二乗和を最小化し、出力には係数、点数、補正前後の RMSE を含めます。

ソースコードは [MIT License](../LICENSE) です。外部の測定データ、実測から得た係数、係数入りフローシートや監査出力は `.local/` または `outputs/` などでローカルに管理し、公開版から除外します。
