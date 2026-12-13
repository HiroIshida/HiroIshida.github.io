---
title: Estimate, Don't Imitate: Reusing Differentiable State-Based Policies for Visuomotor Control
paper_authors: Denis Shcherba, Adrian Abel, Eckart Cobo-Briesewitz, Paul Mattes, Wojciech Samek, Marc Toussaint
venue: arXiv (2026)
arxiv: 2609.34018
date: 2026-12-13
author: Hirokazu Ishida
description: 学習済みRL方策を視覚制御に再利用する効果と、状態推定器にaction lossを加える効果。
---

## 概要

シミュレーションで学習したRL方策 \(\pi(q,x)\) を固定し、実機で直接観測できない入力 \(x\) の推定器だけを学習する。proprioception \(q\) は実測し、物体状態と目標相対量を画像から推定して \(\pi(q,\hat x)\) を実行する。<a class="citation" href="#ref-1">[1]</a>

状態回帰のみで学習した推定器と元のRL方策を組み合わせると、シミュレーションの全5タスクで画像から行動を直接予測するBehavior Cloning（BC）を上回った。AllegroCubeの成功率は画像入力のBCで0.7%、真値入力のBCで0.4%、推定状態を入力したRL方策で79.2%である（Table II）。<a class="citation" href="#ref-1">[1]</a>

提案手法では、状態回帰からaction loss \(L_a\) へ線形に移行し、固定したRL方策を通して行動誤差を推定器に逆伝播する。学習を4万ステップに揃えると、状態回帰のみの場合に比べて成功率が最も伸びたのはTrayPlate（28.9%→64.1%）、次いでPandaSphere（85.2%→94.8%）である。残る3タスクの差は−2.0〜＋2.7ポイントであった（Table III）。<a class="citation" href="#ref-1">[1]</a>

実機のPandaCubeでは提案手法で25試行中19試行に成功した（関節制限で中断した2試行を除く、Table IV）。\(L_a\) の有無を比較したのはシミュレーションのみである。実機でも同様の差が生じるか、推定器の学習ステップ数やモデル容量を増やしても差が残るかは、今後の検証課題である。<a class="citation" href="#ref-1">[1]</a>

## 学習済みRL方策を再利用する効果

下表はシミュレーション各1,000エピソードの閉ループ成功率（Table II）。左の2列はflow matchingで別々に学習したBC方策、右の2列は同一のRL方策への入力だけを変えたもの。<a class="citation" href="#ref-1">[1]</a>

<div markdown="1" style="overflow-x: auto; white-space: nowrap" role="region" aria-label="BC方策とRL方策の閉ループ成功率" tabindex="0">

| タスク | 画像入力の<br>BC方策 | 真値入力の<br>BC方策 | 推定状態入力の<br>RL方策 | 真値入力の<br>RL方策 |
| --- | ---: | ---: | ---: | ---: |
| PandaSphere | 49.6% | 85.0% | 85.2% | 96.2% |
| PandaCube | 5.4% | 45.7% | 99.0% | 99.0% |
| TraySpiral | 36.4% | 23.6% | 90.0% | 96.8% |
| TrayPlate | 11.5% | 4.4% | 28.9% | 84.6% |
| AllegroCube | 0.7% | 0.4% | 79.2% | 82.6% |

</div>

AllegroCubeの真値入力BCには学習時も評価時も真値を与えている。視覚認識を省いても差が埋まらない。デモ軌道上の行動を再現できても、軌道を外れた際のフィードバック則まで同定できるとは限らない、というのが一つの解釈である。<a class="citation" href="#ref-1">[1]</a>

## Action lossが効く条件 {#action-loss}

\(L_s\) は状態の正規化MSE、\(L_a\) はRL方策に推定値と真値を入れたときの行動の二乗誤差。下表は各タスクのRL方策を固定し、真値入力を基準に推定器の学習条件ごとの閉ループ成功率を比較したもの（Table III）。\(d\) は推定する状態の次元、\(\sigma_i\) は各成分の標準偏差、\(p\in[0,1]\) は学習進捗。<a class="citation" href="#ref-1">[1]</a>

<div class="math-scroll">
\[
\begin{aligned}
L_s &= \mathbb E\!\left[\frac1d\sum_{i=1}^d
\left(\frac{\hat x_i-x_i}{\sigma_i}\right)^2\right],\\
L_a &= \mathbb E\big[\|\pi(q,\hat x)-\pi(q,x)\|_2^2\big].
\end{aligned}
\]
</div>

| 推定器の損失 | AllegroCube | TrayPlate |
| --- | ---: | ---: |
| 真値入力 | 82.6% | 84.6% |
| 状態のみ \(L_s\) | 79.2% | 28.9% |
| 線形 <span style="display: inline-block">\((1-p)L_s+pL_a\)</span> | 77.2% | 64.1% |
| cosine <span style="display: inline-block">\((1-w)L_s+wL_a\)</span> | 78.1% | 66.3% |
| 中間で切替 <span style="display: inline-block">\(L_s\) → \(L_a\)</span> | 79.1% | 0.8% |
| 等重み \(L_s+L_a\) | 8.7% | 0.8% |
| 固定重み <span style="display: inline-block">\(L_s+0.1L_a\)</span> | 78.3% | 62.8% |
| 行動のみ \(L_a\) | 0.0% | 0.5% |

真値入力から状態回帰のみの推定器に替えると、成功率はAllegroCubeで3.4ポイント、TrayPlateで55.7ポイント落ちる。そこから \(L_a\) の重みを線形に増やすと、**AllegroCubeで−2.0ポイント、TrayPlateで＋35.2ポイント**。まず真値入力からの低下幅を測り、大きい場合に \(L_a\) を試すのがよさそうである。

平板を傾けて2球を各目標位置に運ぶTrayPlateでは、中間で一気に切り替えると0.8%だが、cosineで66.3%、固定重み0.1でも62.8%なので、線形移行が必須とは言えない。表の \(w=(1-\cos(\pi p))/2\)。中間切替・等重み・固定重みは各1シード、残る推定器は3シード平均。<a class="citation" href="#ref-1">[1]</a>

## 参考文献

<ol class="references">
  <li id="ref-1">Denis Shcherba, Adrian Abel, Eckart Cobo-Briesewitz, Paul Mattes, Wojciech Samek, Marc Toussaint. <cite><a href="https://arxiv.org/pdf/2609.34018v1">Estimate, Don't Imitate: Reusing Differentiable State-Based Policies for Visuomotor Control</a></cite>. arXiv:2609.34018v1, 2026. §III–V, Tables II–IV. <a href="https://youtu.be/G3_gS-dAztk">実験動画</a>.</li>
</ol>
