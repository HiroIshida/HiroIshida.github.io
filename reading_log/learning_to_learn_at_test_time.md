---
title: [WIP, 理解できてない] Learning to (Learn at Test Time): RNNs with Expressive Hidden States
paper_authors: Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin
venue: ICML (2025)
arxiv: 2407.04620
date: 2026-12-15
author: Hirokazu Ishida
description: 文章を読みながら何を学習するのか。線形モデルの二乗誤差を下げる操作と、連想記憶の書き換えがどうつながるかを考える。
---

## 概要

RNNは文章をどれだけ読み進めても、続きを予測するのに役立つ情報を固定サイズの隠れ状態に収めなければならない。ところで、大量のデータから予測に役立つ規則性を抽出して、固定サイズの重みに蓄えるというのは、機械学習が普段からやっていることである。ならば、文脈を記憶するのにも学習を使えないか（§1, 2.1）。<a class="citation" href="#ref-1">[1]</a>

Test-Time Training（TTT）層では、**推論時に読む一つの文章を、一つの訓練データセットとみなす**。層の中に小さなモデルを持ち、一つひとつのトークンを訓練例として、その重みを勾配降下法で更新する。このモデルの重みがRNNの隠れ状態であり、学習がそのまま状態遷移になる（Figure 3、Table 2）。<a class="citation" href="#ref-1">[1]</a>

では、文章を読みながら何を学習し、その結果をどう使うのか。線形モデルで考えると、メモリの指定した番地に値を上書きする操作を、勾配降下の1ステップとして書ける。ここに、学習を記憶に使うという発想の面白さがある。

## 推論中に何を学習するのか

時刻 \(t\) にTTT層に入る特徴ベクトルを \(x_t\)、層内のモデルを \(f\)、その重みを \(w\) とする。\(x_t\) を二通りに射影し、一方の特徴 \(k_t=Kx_t\) からもう一方の特徴 \(v_t=Vx_t\) を予測するように \(f\) を学習させる。教師信号 \(v_t\) も今の入力から作れるので、次のトークンがわからない推論時にも予測誤差を計算できる。

原論文の基本形に沿って、1トークンずつ学習率 \(\eta\) で重みを更新する場合を考える。更新後のモデルには、同じ入力から作った \(q_t=Qx_t\) を与え、その結果を層の出力 \(z_t\) とする（§2.1–2.3、式(2), (4), (5)）。<a class="citation" href="#ref-1">[1]</a>

<div class="math-scroll">
\[
\begin{aligned}
\ell_t(w) &= \|f(k_t;w)-v_t\|_2^2,\\
w_t &= w_{t-1}-\eta\nabla_w\ell_t(w_{t-1}),\\
z_t &= f(q_t;w_t).
\end{aligned}
\]
</div>

<figure class="diagram" id="ttt-state-transition" markdown="1">
<img src="../asset/ttt_state_transition.svg" width="540" height="320" style="display: block; width: 100%; max-width: 610px; height: auto; margin: 0 auto" alt="更新前のモデルに k を与え、予測と v の誤差で重みを更新する。更新後のモデルに q を与えて得た出力を次の層へ、重みを次の時刻へ渡す。">
<figcaption markdown="1">左右の \(f\) は同じモデルである。左の予測 \(\hat v_t\) と教師信号 \(v_t\) のずれから更新量（橙）を求める。次の時刻に引き継ぐのは重み \(w_t\)（青）、次の層に渡すのは右の出力 \(z_t\) である。<a class="citation" href="#ref-1">[1]</a></figcaption>
</figure>

この層内の学習をinner loopと呼ぶ。\(k_t\) から \(v_t\) をうまく予測できても、\(z_t\) が文章の続きを予測するのに役立つとは限らない。そこで事前学習（outer loop）では、言語モデルの次トークン予測誤差を、層内の重みを更新する過程にまで逆伝播する。何から何を予測させるかを決める \(K,V\) と、学習したモデルに何を入力するかを決める \(Q\) を、次トークン予測に役立つように一緒に学ぶのである。推論時にはこれらの行列を固定し、系列ごとに共通の初期値 \(w_0\) から \(w\) を更新する（§2.2–2.3, 2.7）。<a class="citation" href="#ref-1">[1]</a>

## なぜ書き込み先と読み出し先を分けるのか

たとえば \(A,B,A\) と読んだところで、次に何が来るかを予測したいとする。直前に読んだ2文字からは「\(B\) の次に \(A\) が来た」と学習できる。ところが、今知りたいのは「\(A\) の次に何が来るか」である。ここで使いたいのは、一つ前に学習した「\(A\) の次に \(B\) が来た」という情報である。

説明のため、\(x_t\) に直前と現在の文字の情報が入っていると仮定し、\(K\) で直前の文字を、\(V,Q\) で現在の文字を取り出す。各文字の次に来た文字を一つずつ記憶できるとすると、読み書きは次のようになる。

| 読んだ系列 | \(k_t\) → \(v_t\) を記憶 | \(q_t\) で問い合わせ |
| --- | --- | --- |
| \(A,B\) | \(A\) → \(B\) | \(B\) の次は？ |
| \(A,B,A\) | \(B\) → \(A\) | \(A\) の次は？ |

最後の時点で \(f\) に \(k_t=B\) を入力すると、今読んだ \(A\) が返る。\(q_t=A\) を入力すれば、以前に記憶した \(B\) が返る。書き込み先と読み出し先を別々に指定できると、今の入力を覚えながら、それとは別の過去の記憶を利用できる。この例では \(v_t=q_t\) である。三つの記号は役割の違いを表し、値が互いに異なる必要はない。

## メモリの上書きを勾配降下で表す

原論文では、学習をデータの圧縮とみなすところから議論が始まる。<a class="citation" href="#ref-1">[1]</a> ここでは逆に、メモリの読み書きから出発してみる。層内のモデルを線形写像 \(f(q;W)=Wq\) に限定し、重みを行列 \(W\) で表す。以下では時刻の添字を省く。

行列 \(W\) の各列に一つずつ値を記憶させる。第 \(i\) 成分だけが1で残りが0のベクトルを \(e_i\) とすると、\(We_i\) は \(W\) の第 \(i\) 列である。つまり \(q=e_i\) を指定して \(Wq\) を計算すれば、\(i\) 番地の値を読み出せる。<a class="citation" href="#ref-2">[2]</a>

では、\(i\) 番地だけを \(v\) で上書きするにはどうすればよいか。\(k=e_i\) とおくと、現在の値は \(Wk\) なので、この列に \(v-Wk\) を足せばよい。右から \(k^\top\) を掛けて外積を作ると、第 \(i\) 列だけがこの差分で、ほかの列はすべて0の行列になる。したがって、書き込み後の行列 \(W'\) は

<div class="math-scroll">
\[
W'=W+(v-Wk)k^\top
\]
</div>

となる。一方、\(k\) から \(v\) を予測する線形モデルを、冒頭と同じ二乗誤差で学習するとどうなるか。

<div class="math-scroll">
\[
\begin{aligned}
\ell(W)&=\|Wk-v\|_2^2,\\
\nabla_W\ell(W)&=2(Wk-v)k^\top,\\
W'&=W-\tfrac12\nabla_W\ell(W)\\
&=W+(v-Wk)k^\top.
\end{aligned}
\]
</div>

学習率を \(1/2\) とした勾配降下の1ステップが、先ほどの上書きとちょうど一致する。たとえば \(A,B\) をそれぞれ \(e_1,e_2\) で表すと、上の例ではまず第1列に \(e_2\) を書き込み、次に第2列に \(e_1\) を書き込む。このとき第1列は変わらないので、\(W'e_1\) から以前に記憶した \(e_2\) を取り出せる。

さらに、番地 \(k,q\) を任意の単位ベクトルに広げる。同じ書き込みによって、問い合わせ \(q\) への答えはどれだけ変わるか。

<div class="math-scroll">
\[
W'q-Wq=(v-Wk)(k^\top q).
\]
</div>

\(q=k\) なら \(W'q=v\) となり、\(q\) が \(k\) と直交すれば答えは変わらない。それ以外の問い合わせには、内積 \(k^\top q\) に応じて書き込みの影響が及ぶ。似た手がかりで関連する値を取り出せる一方、別の記憶に干渉することもある。これが行列を使った連想記憶の見方である。<a class="citation" href="#ref-2">[2]</a>

この見方では、\(Kx_t\) が書き込み先、\(Vx_t\) が書き込む値、\(Qx_t\) が読み出し先に対応する。事前学習で獲得するのは、文章の続きを予測するために、**今読んだ情報をどこに書き込み、そこまでに蓄えた情報のどこを読むか**という規則である。

## 参考文献

<ol class="references">
  <li id="ref-1">Yu Sun et al. <cite><a href="https://arxiv.org/pdf/2407.04620v4">Learning to (Learn at Test Time): RNNs with Expressive Hidden States</a></cite>. <a href="https://proceedings.mlr.press/v267/sun25h.html">ICML 2025</a>. arXiv:2407.04620v4, §1, 2.1–2.3, 2.7, 4.2.</li>
  <li id="ref-2">Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. <cite><a href="https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf#page=4">Linear Transformers Are Secretly Fast Weight Programmers</a></cite>. ICML 2021, 式(24), (25), <a href="https://proceedings.mlr.press/v139/schlag21a/schlag21a-supp.pdf">Supplementary Material</a>, §A.1–A.2.</li>
</ol>
