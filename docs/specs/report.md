# 怎样呈现成绩单

## 负责什么

同一份结果生成中英文终端成绩单、离线网页和论文插图。输出选择见[接口](interface.md)，判词由[判卷](grading.md)提供。

## 输入和输出

输入为整项研究或一道题的结果、语言和显示宽度。终端先看总表和体检，再看各题。单题按问题、上限、答卷、结论、拆分、训练量和复算信息阅读。网页阅读页按下面的顺序组织。

1. **总览。** 研究的名称、规模、数据体检的结论，每道题一行：题名、克隆数、起点上限、最高得分。有提醒的题名旁写明“! 提醒”，悬停或用键盘聚焦可查看原因。点一行跳到那道题。只有一道题或独立试题时，直接从那道题开始。
2. **问题和一句话概括。**
3. **各方法离上限还有多远。** 所有答卷共用从 0 到 100 的刻度，起点上限用竖线标出，误差范围画成浅色带。每份答卷一条横条加误差线，旁边写得分和差距。两条赛道各有小标题。竖线和色带对齐所有横条，避开赛道标题和窄屏上方的文字。
4. **起点上限和共同条件。** 说明上限适用于哪些起点、依据多少克隆重复结局估计。
5. **同一克隆的两份结局。** 每个评估克隆一行，左右并列画出各分支里各类结局的比例，按一致程度排序。按实验写孔、培养或小鼠和编号，如“孔 1”和“孔 2”。自定义分支保留原列名，无列名时写“分支”。读者可以直接看见起点上限从哪里来。数值题画成连线的两个点。克隆数超过 400 时等距抽取，并写明画了多少。
6. **差距从哪里来。** 学习曲线、按早期细胞数分层。
7. **每种类型。**
8. **答卷之间的比较**、换一种筛法、上限的对照、其他分层。
9. **最值得看的 10 个克隆。**
10. **这些数字不能说明什么。**
11. **计算设置与数据指纹**，默认折叠。

[概览](../overview.md)解释读数。没有对应结果的段落省略。

## 必须满足的规则

- **REP-01** 初次出现分数时解释零分、满分、上限和分数与命中率的区别，说明重复估计有误差，并写明“起点上限假设克隆编号相同的细胞来自同一祖先。” `test_score_guide_and_negative_between`、`test_uncertainty_when_start_determines_everything`
- **REP-02** 网页和终端用相同的数字、判词和提醒。百分制分数保留一位小数，不显示负零。 `test_numbers_agree_across_outputs`、`test_wording_agrees_with_web`、`test_shared_interval_format`
- **REP-03** 先列内置方法，再按交卷顺序列全答卷。提及最高分不改变基准，同分仍分别列出。 `test_main_numbers_and_reproduction`、`test_single_report_in_reading_order`、`test_shared_conclusion_and_tied_scores`
- **REP-04** 坐标和缺游走提醒紧跟得分，样本、结局、分支和拆分提醒紧跟上限。无答卷时全部跟上限。 `test_warning_targets`、`test_warning_positions`、`test_overview_notices`
- **REP-05** 总表区分停止、放行和未检查。异常题标出提醒，放行理由保留。 `test_order_and_values`、`test_check_stop_and_acceptance`、`test_skips_and_untrusted_text`
- **REP-06** 类别题展示赛道、类型份额和成绩、训练量与分层、筛法和对照。稀有类型按[计分](scoring.md)只列名称。 `test_only_ceiling_and_rare_classes`、`test_sparse_class_warning`、`test_study_sections`
- **REP-07** 条件题的行和列列出相同的条件，对角线是同条件不同重复，样本不足的格子只给数量和缺值标记。 `test_condition_overview_and_headers`、`test_only_conditions`
- **REP-08** 数值题写明单位，按猜平均、各答卷、看清起点列典型误差。 `test_numeric_reports`、`test_numeric_ceiling_only`
- **REP-09** 合并相同结论，外部预测表过多时按全部或最后几份说明来源。 `test_one_prediction_source_line`、`test_many_prediction_tables_fit_one_line`
- **REP-10** 横条超界仍显示真实数值，负上限给解释，拆分克隆不同要注明。 `test_scores_on_both_sides_of_scale`、`test_breakdown_explains_different_clones`、`test_zero_tolerance_in_notes`
- **REP-11** 终端按显示宽度排版，80 列能读中英文。管道或设置 NO_COLOR 时不用颜色，不支持 UTF-8 时退到 ASCII。 `test_width_and_color`、`test_large_study_width`、`test_ascii_fallback`、`test_show`
- **REP-12** 复算信息列版本、种子、抽样次数和输出位置，依次优先用相对路径、主目录缩写和绝对路径。 `test_main_numbers_and_reproduction`、`test_report_paths`
- **REP-13** 多题网页从总览跳到题目，单题直接展示。得分与上限共用刻度，超过 400 个克隆的结局图保留首尾。 `test_study_overview_and_reading_order`、`test_shared_ruler`、`test_outcome_sample_and_order`
- **REP-15** 输入文字在网页转义，终端清除控制字符。网页只允许摘要匹配的内嵌脚本执行。 `test_all_input_surfaces_are_plain_text`、`test_study_inputs_escaped`、`test_trusted_script_digest`、`test_names_and_control_sequences`
- **REP-16** 演示页按完整提醒分页，重复显示受影响的图和上限。 `test_presenter_paginates_notices`
- **REP-17** 阅读页按 P 进入演示，方向键、空格、点击或滑动翻页，F 全屏，O 回总览，Esc 回原位置。横滑只翻一页，阻止该手势的合成点击。如果浏览器没生成点击，之后第一次独立点击仍应生效。 `test_presenter_paginates_notices`
- **REP-18** 悬停或聚焦答卷时跨图突出同一条目。深浅色可切换，断网、打印、禁用脚本或减少动效时阅读内容完整。 未覆盖
- **REP-19** 演示多题时先给总览，页脚显示题号与题内进度。单题直接开始。每题依次呈现问题、重复结局、上限、各方法、差距、逐类结果和解释边界。 未覆盖
- **REP-20** 静态成绩图每份答卷一行，深灰点和横线标出得分及 95% 区间，旁列百分制得分。竖线和浅灰带标出起点上限及其 95% 区间，上限数值标在线正上方，靠边时向内对齐。横轴容纳全部点和区间，刻度为 20 的倍数，细线标零分。轴名为“得分（0 分 = 每个克隆都猜总体比例）”，数值题改为都猜平均值。 `test_print_scores`、`test_ceiling_label`
- **REP-21** 静态结局图按网页相同顺序画全部克隆，每行并列各分支的类型比例，只用纯色区分，图例与各行从左到右的类型顺序相同。数值题用线连接各分支的点。 `test_print_outcomes`
- **REP-22** 论文插图宽 180 mm，白底，深色字 7 至 9 磅，不写标题句和结论。研究名和题名只进 PDF 元数据。PDF 嵌入 TrueType 字体，同环境重复导出两种格式逐字节相同。 `test_figure_files`、`test_print_scores`
- **REP-23** 数字和拉丁字母依次选用 Helvetica、Arial、Liberation Sans、DejaVu Sans。中文图再加中文系统字体回退，找不到时提示安装或改用英文。全部候选字体均不含某字时指出该字，停止导出。 `test_figure_fonts`、`test_font_fallback`
- **REP-24** 静态结局图主体每行最多 4 磅，超过 90 mm 时压缩至 90 mm。每行不足一个输出像素时加高，保留全部克隆。类别题行间无缝，左侧注明“克隆（n = 实际数量），按两边一致程度排序”。 `test_print_outcomes`、`test_clone_height`
- **REP-25** 用正常视觉和红、绿、蓝三种色盲模拟核对印刷配色。项目要求相邻色块的 CIE L* 明度差至少为 15，含循环接缝。 `test_print_palette`
- **REP-26** 结局图超过 12 类时拒绝混用颜色。缺少明细却已有同名结局图时，写任何图之前停止并提示换目录，不删除原图。 `test_overlapping_colors`、`test_stale_outcomes`

## 关键参数和来源

设计目标为正文每行至多 72 个字符，图用内嵌 SVG。绿、金、灰分别表示预测到、未预测到、起点决定不了。数字直接呈现终值，动效只改位置和透明度，至多 0.6 秒。

## 已知局限

网页只展示已有结果。交互和排版需另在 390、1280、1920×1080 像素视口做[人工检查](../../CONTRIBUTING.md)。
