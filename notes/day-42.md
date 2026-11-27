Dense retrieval matches meaning. It can miss a rare name or an exact string.

BM25 matches terms, weighted by how rare they are. It misses paraphrases.

Hybrid runs both and merges the ranked lists.

Today I measure whether that merge raises gold-id hit@1 on the twenty audit questions, compared with dense alone.

I am not tuning the merge weight after I see the number.

# Output

{'index': 8490, 'question': 'What has given a boost to manufacturing in recent years?', 'i': 15} processed by BM25 not by Dense
{'index': 1737, 'question': 'What type of Turing machine is capable of multiple actions and extends into a variety of computational paths?', 'i': 16} processed by BM25 not by Dense
{'index': 4460, 'question': 'A complete loss of rainforest cover may be caused by what type of emissions?', 'i': 17} processed by BM25 not by Dense
{'index': 9704, 'question': 'Mohammad Iqbal was what type of father to the State of Pakistan?', 'i': 20} processed by BM25 not by Dense
+---------+---------------+------------------+-----------------+----------------+
|   Index |   Gold Hit ID |   Dense Hit@1 ID |   BM25 Hit@1 ID |   RRF Hit@1 ID |
+=========+===============+==================+=================+================+
|       1 |            84 |               84 |              84 |             84 |
+---------+---------------+------------------+-----------------+----------------+
|       2 |          1578 |             1578 |            1578 |           1578 |
+---------+---------------+------------------+-----------------+----------------+
|       3 |            91 |               91 |              91 |             91 |
+---------+---------------+------------------+-----------------+----------------+
|       4 |          1319 |             1319 |            1319 |           1319 |
+---------+---------------+------------------+-----------------+----------------+
|       5 |           866 |              866 |             866 |            866 |
+---------+---------------+------------------+-----------------+----------------+
|       6 |           855 |              855 |             855 |            855 |
+---------+---------------+------------------+-----------------+----------------+
|       7 |          1407 |             1407 |            1407 |           1407 |
+---------+---------------+------------------+-----------------+----------------+
|       8 |           100 |              100 |             100 |            100 |
+---------+---------------+------------------+-----------------+----------------+
|       9 |           376 |              376 |             376 |            376 |
+---------+---------------+------------------+-----------------+----------------+
|      10 |          1763 |             1763 |            1763 |           1763 |
+---------+---------------+------------------+-----------------+----------------+
|      11 |          1545 |             1546 |            1546 |           1546 |
+---------+---------------+------------------+-----------------+----------------+
|      12 |           719 |              715 |             718 |            731 |
+---------+---------------+------------------+-----------------+----------------+
|      13 |           635 |              621 |             621 |            621 |
+---------+---------------+------------------+-----------------+----------------+
|      14 |          1279 |             1284 |            1285 |           1284 |
+---------+---------------+------------------+-----------------+----------------+
|      15 |          1624 |              469 |            1624 |           1624 |
+---------+---------------+------------------+-----------------+----------------+
|      16 |           253 |              252 |             253 |            253 |
+---------+---------------+------------------+-----------------+----------------+
|      17 |           800 |              799 |             800 |            800 |
+---------+---------------+------------------+-----------------+----------------+
|      18 |           905 |              908 |             909 |            909 |
+---------+---------------+------------------+-----------------+----------------+
|      19 |          1011 |              990 |            1043 |           1043 |
+---------+---------------+------------------+-----------------+----------------+
|      20 |          1864 |             1857 |            1864 |           1857 |
+---------+---------------+------------------+-----------------+----------------+
Total questions where Dense Hit@1 matches Gold ID: 10 / 20
Total questions where BM25 Hit@1 matches Gold ID: 14 / 20
Total questions where BM25 Hit@1 matches Gold ID: 13 / 20

# Notes

Dense hit@1: 10/20
BM25 hit@1: 14/20
Hybrid hit@1: 13/20
One question BM25 found that dense missed: 'What has given a boost to manufacturing in recent years?'
One question dense found that BM25 missed: None
Would I ship hybrid for this corpus: No, there's a marked degradation from the BM25 performance for this corpus. As we postulated from the theory, the hybrid RRF would help if the corpus contained natural language and exact terms but our corpus mostly leans towards the latter, so adding the hybrid ranking results in a little loss of performance.

What I still find shaky, in full sentences:
- In the industry, I'm guessing FDEs just experiment with the corpus and sample tasks to understand which retrieval mechanism works best in practice. Is that correct? Is a lot of trial and error involved or has the industry settled on a "common sense" baseline and then you either suffer the baseline (if you don't have time/resources) or you work your way up from there?