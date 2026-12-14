---
title: Test-Time Training with Self-Supervision for Generalization under Distribution Shifts
paper_authors: Yu Sun, Xiaolong Wang, Zhuang Liu, John Miller, Alexei A. Efros, Moritz Hardt
venue: ICML (2020)
arxiv: 1909.13231
date: 2026-12-14
author: Hirokazu Ishida
description: テスト入力から教師信号を生成してモデルを更新する仕組みと、補助タスクの学習が主タスクに役立つ条件。
---

## 概要

Test-Time Training（TTT）は、ラベルのないテスト入力そのものを使ってモデルを分布の変化に適応させる手法である。主タスクの正解がわからなくても、入力から教師信号を自動生成できる補助タスクを用意すれば、テスト時にもその損失を計算できる。訓練時には両タスクで特徴抽出器を共有し、二つの損失の和を最小化する。テスト時には補助タスクの損失で特徴抽出器を更新してから、同じ入力に対して主タスクの予測を行う（§2）。<a class="citation" href="#ref-1">[1]</a>

本論文の主タスクは物体分類、補助タスクは画像に加えた回転角の予測である。CIFAR-10の公開実装では、テスト画像1枚からランダムな切り出しと左右反転で32枚を作り、各画像を0、90、180、270度のいずれかにランダムに回す。32枚分の回転角予測の交差エントロピーを平均し、その勾配で重みを1回更新するのが1ステップである。論文の式(3)では共有特徴抽出器だけを更新し、公開実装の既定設定では補助ヘッドも更新する（§2–3）。<a class="citation" href="#ref-1">[1]</a><a class="citation" href="#ref-2">[2]</a>

教師信号を生成できても、補助タスクの学習が主タスクに役立つとは限らない。共有特徴抽出器の重み \(\theta_e\) に対する主タスクと補助タスクの勾配をそれぞれ \(g_m, g_s\) とする。学習率 \(\eta\)（実験では0.001）で \(\theta_e \leftarrow \theta_e-\eta g_s\) と更新すると、主タスクの損失の変化は一次近似で \(\Delta L_m \simeq -\eta\,g_m^\top g_s\) となる。したがって、両勾配の内積が正なら十分小さい学習率で主タスクの損失も下がる（§3–4）。<a class="citation" href="#ref-1">[1]</a>

<figure class="diagram" id="gradient-alignment">
<img src="../asset/ttt_gradient.svg" width="440" height="208" style="display: block; width: 100%; max-width: 360px; height: auto; margin: 0 auto" alt="主タスクの損失を下げる向きは右、補助タスクによる更新は右上を向く。更新の右向きの成分が主タスクの損失を下げる。">
</figure>

CIFAR-10で共同学習したResNet-26を、CIFAR-10-Cの強度5のガウスノイズで評価すると、重みを固定した場合の分類誤り率は49.4%であった。画像ごとに訓練終了時の重みから10ステップ更新するTTTでは45.6%、前の画像で得た重みを引き継いで1ステップずつ更新するTTT-Onlineでは25.8%に下がった。一方、劣化のない元画像では順に8.1%、7.9%、8.2%と差が小さい（§3.1、Table A2）。<a class="citation" href="#ref-1">[1]</a>

## 更新前の勾配の内積は、1万回の逐次更新の効果とも相関する {#figure-4}

TTT-Onlineで1万枚目の画像を受け取ったとき、モデルはすでに9,999回更新されている。次の1ステップでこの画像の分類損失がどれだけ変わるかを一次近似するには、その時点の重み \(\theta_{9999}\) で二つの勾配を求める必要がある。ところが、著者らはモデルを訓練終了時の重み \(\theta_0\) に固定したまま、1万枚分の勾配の内積を測った。それでも、内積が大きい劣化条件ほど、1万枚を順に分類したときの誤り率が大きく改善した。相関係数は **0.89** である（§4、Figure 4）。<a class="citation" href="#ref-1">[1]</a><a class="citation" href="#ref-2">[2]</a>

原論文のFigure 4の各点は、CIFAR-10-Cの「強度5のガウスノイズ」のような一つの劣化条件 \(c\) に対応する。劣化の種類が15通り、強度が5段階あるので、各図に75点ある。同じ条件なら、両図で横軸の平均内積 \(X_c\) は共通で、縦軸の分類誤り率の改善幅 \(Y_c\) が手法によって変わる（§3.1、Figure 4）。<a class="citation" href="#ref-1">[1]</a><a class="citation" href="#ref-2">[2]</a>

<figure class="diagram" aria-label="原論文Figure 4　更新前の勾配の内積と分類誤り率の改善幅">
<div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 16px 12px">
<div style="flex: 1 1 320px; max-width: 420px; text-align: center">
TTT　\(r = 0.93\)
<img src="../asset/ttt_figure4_standard.png" width="1155" height="840" style="display: block; width: 100%; height: auto" alt="TTTでは勾配の内積が大きい条件ほど分類誤り率の改善幅が大きく、最大で約4.5ポイント。">
</div>
<div style="flex: 1 1 320px; max-width: 420px; text-align: center">
TTT-Online　\(r = 0.89\)
<img src="../asset/ttt_figure4_online.png" width="1155" height="840" style="display: block; width: 100%; height: auto" alt="TTT-Onlineでも勾配の内積が大きい条件ほど改善幅が大きく、最大で約34ポイント。">
</div>
</div>
<figcaption>点の色は劣化の強度（Level 1が最弱、5が最強）。青線は回帰直線、帯は99%信頼区間。縦軸の目盛りは両図で異なる。<a href="https://proceedings.mlr.press/v119/sun20b.html">Sun et al.（ICML 2020）</a> のFigure 4から両パネルを抜粋し、手法名と相関係数を上に付記。© 2020 Yu Sun et al. <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。<a class="citation" href="#ref-1">[1]</a></figcaption>
</figure>

横軸 \(X_c\) を求めるために、公開実装では条件 \(c\) の1万枚を128枚ずつのミニバッチ \(B_1,\ldots,B_K\) に分ける（\(K=79\)、最後は16枚）。バッチ \(B_k\) での物体分類と回転角予測の平均損失をそれぞれ \(L_m, L_s\) とする。各タスク \(t\in\{m,s\}\) について、共有特徴抽出器の重みに関する勾配 \(g_{t,k}(\theta_0)=\nabla_{\theta_e}L_t(B_k;\theta_0)\) を求める。バッチごとに二つの勾配の内積をとり、得られた79個の値を平均する。<a class="citation" href="#ref-2">[2]</a>

<div class="math-scroll">
\[
X_c = \frac{1}{K}\sum_{k=1}^{K}
g_{m,k}(\theta_0)^\top g_{s,k}(\theta_0).
\]
</div>

ここで \(L_m\) は各画像の正解クラスを使って計算し、\(L_s\) は各画像を4通りすべての角度に回して計算する。正解クラスはこの分析と誤り率の集計に使うが、テスト時の重みの更新には使わない。<a class="citation" href="#ref-2">[2]</a>

縦軸 \(Y_c\) を求めるときは、画像を1枚ずつ受け取り、重みを更新してからその画像を分類する。重み \(\theta\) から出発し、\(i\) 枚目の画像 \(x_i\) だけを使って \(n\) ステップ更新した重みを \(U_i^{(n)}(\theta)\) と書く。各ステップで \(x_i\) から新たに32枚を作り、回転角予測の損失で更新する。<a class="citation" href="#ref-2">[2]</a>

| 手法 | 更新前 | 分類時 \(\theta_i\) |
| --- | --- | --- |
| TTT | \(\theta_0\) | \(U_i^{(10)}(\theta_0)\) |
| TTT-Online | \(\theta_{i-1}\) | \(U_i^{(1)}(\theta_{i-1})\) |

重み \(\theta\) で \(x_i\) を誤分類したら \(e_i(\theta)=1\)、正解なら \(0\) とする。\(N=10{,}000\) 枚について、重みを \(\theta_0\) に固定した場合に比べて分類誤り率が何ポイント下がったかを求める。<a class="citation" href="#ref-2">[2]</a>

<div class="math-scroll">
\[
Y_c = \frac{100}{N}\sum_{i=1}^{N}
\bigl[e_i(\theta_0)-e_i(\theta_i)\bigr].
\]
</div>

たとえば強度5のガウスノイズでは、TTTの改善幅は \(49.4-45.6=3.8\) ポイント、TTT-Onlineでは \(49.4-25.8=23.6\) ポイントである。後者の誤り率25.8%は、1枚目を \(\theta_1\) で、2枚目を \(\theta_2\) でというように、各時点の重みで分類した結果を集計した値である。1万回更新した \(\theta_{10000}\) で分類するのは最後の1枚だけである（Table A2）。<a class="citation" href="#ref-1">[1]</a><a class="citation" href="#ref-2">[2]</a>

75条件にわたる \(X_c\) と \(Y_c\) のPearsonの相関係数は、毎回 \(\theta_0\) から更新を始めるTTTで0.93、最初の1枚だけ \(\theta_0\) から更新を始めるTTT-Onlineでも0.89であった（Figure 4）。<a class="citation" href="#ref-1">[1]</a><a class="citation" href="#ref-2">[2]</a>

一次近似でわかるのは、勾配を測った重みから1ステップ進んだときの分類損失の変化である。更新を重ねれば両勾配の向きは変わり得るし、分類損失が下がっても予測クラスが変わるとは限らない。それでも、訓練終了時の重みで測った内積が、1万回の逐次更新を通じた分類誤り率の改善幅とここまで強く相関する。これがこの実験の非自明で面白いところである。

## 参考文献

<ol class="references">
  <li id="ref-1">Yu Sun, Xiaolong Wang, Zhuang Liu, John Miller, Alexei A. Efros, Moritz Hardt. <cite><a href="https://proceedings.mlr.press/v119/sun20b/sun20b.pdf#page=7">Test-Time Training with Self-Supervision for Generalization under Distribution Shifts</a></cite>. ICML 2020, PMLR 119, pp. 9229–9248. §2–4, Figure 4, Table A2.</li>
  <li id="ref-2">Yu Sun et al. <cite><a href="https://github.com/yueatsprograms/ttt_cifar_release/tree/acac817fb7615850d19a8f8e79930240c9afe8b5">TTT Code Release</a></cite>. CIFAR-10の公開実装（<code>acac817</code>）。<a href="https://github.com/yueatsprograms/ttt_cifar_release/blob/acac817fb7615850d19a8f8e79930240c9afe8b5/script_test_c10.py#L53-L93">バッチサイズの設定</a>、<a href="https://github.com/yueatsprograms/ttt_cifar_release/blob/acac817fb7615850d19a8f8e79930240c9afe8b5/test_calls/test_adapt.py#L52-L119">テスト時の更新と誤り率の集計</a>、<a href="https://github.com/yueatsprograms/ttt_cifar_release/blob/acac817fb7615850d19a8f8e79930240c9afe8b5/test_calls/test_initial.py#L34-L65">更新前の評価</a>、<a href="https://github.com/yueatsprograms/ttt_cifar_release/blob/acac817fb7615850d19a8f8e79930240c9afe8b5/utils/test_helpers.py#L66-L91">勾配の内積</a>、<a href="https://github.com/yueatsprograms/ttt_cifar_release/blob/acac817fb7615850d19a8f8e79930240c9afe8b5/show_grad.py#L20-L53">Figure 4の作図</a>。</li>
</ol>
