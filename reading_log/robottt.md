---
title: RoboTTT: Context Scaling for Robot Policies
paper_authors: Yunfan Jiang, Yevgen Chebotar, Ruijie Zheng, Fengyuan Hu, Yunhao Ge, Jimmy Wu, Tianyuan Dai, Scott Reed, Li Fei-Fei, Yuke Zhu, Linxi "Jim" Fan
venue: arXiv (2026)
arxiv: 2607.15275
date: 2026-12-30
author: Hirokazu Ishida
description:
---

## 概要
Groot 1.7のSelf/Cross-attentionの後にTTT層を加える. この層を"最強のLSTM"のように使い, DaggerやIn-Context学習などに応用している.

FM loss maskを0にした区間はcontextとしてのみ使い, 1にした区間はlossの計算にも使う. 例えば, 人間の動画ではmaskを0にする. 通常のテレオペデータではmaskを1にするが, Daggerでは自律操作の区間を0にし, 介入区間だけを1にする.

TTT層の入力は (reg, state, action) であり, VL tokenは含まれない. VLの情報はレジスタ token (reg) を介してTTT層に伝わると考えられる. 原理的にはstate tokenやaction tokenもこの役割を担えるが, 前者は入力の状態を, 後者は出力の行動を表す必要があり, 学習できる表現には制約がある. 著者らがregの有無で成功率を比較したところ, regを入力に含めた場合の方が18％程度高かった.

## In context learningの詳細
TTT層の事前学習には, 人間とロボットのデータを合わせて217000エピソード用いる. GB200を16枚使い, 30kステップ学習する. 次に, Circuitなどの個別タスクごとに全パラメータを対象にfine tuningを行う. ICLに用いる人間のデモは100~400本で, 実機データは360エピソード程度である. この段階ではGB200を8枚使い, 20Kステップ学習する.

なお, BCやDaggerでも, 事前学習の内容はICLと同じと考えられる.



