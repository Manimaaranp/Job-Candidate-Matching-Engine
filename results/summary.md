# Results summary (seed 42)

## C4 ranking on test candidates

| configuration | P@5 | P@10 | P@20 | R@5 | R@10 | R@20 | MAP | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF only | 0.7 | 0.6375 | 0.525 | 0.2057 | 0.3731 | 0.6144 | 0.5791 | 0.6545 | 0.8125 |
| word2vec only | 0.7 | 0.65 | 0.5375 | 0.2043 | 0.3786 | 0.6283 | 0.5926 | 0.6684 | 0.8333 |
| skill-match only | 0.475 | 0.45 | 0.35 | 0.1405 | 0.2616 | 0.4073 | 0.3891 | 0.4701 | 0.6637 |
| fused TF-IDF + skill (a=0.8) | 0.675 | 0.625 | 0.5125 | 0.1974 | 0.3648 | 0.6005 | 0.5795 | 0.6643 | 0.9167 |
| fused word2vec + skill (a=0.9) | 0.7 | 0.65 | 0.5125 | 0.203 | 0.3786 | 0.5977 | 0.5908 | 0.6658 | 0.8125 |

## C5/C6 shortlist classification (test pairs)

| model | accuracy | macro_f1 | train_time_s |
|---|---|---|---|
| Linear SVM (scratch) | 0.9035 | 0.7048 | 0.24 |
| Feed-forward NN | 0.9085 | 0.7119 | 0.6 |

sklearn LinearSVC: 0.7007 macro-F1

## C7 sentiment (test)

| run | macro_f1 | accuracy |
|---|---|---|
| svm_tfidf_neg | 0.7813 | 0.7843 |
| nn_tfidf_neg | 0.6646 | 0.6667 |
| svm_w2v_cv_corpus | 0.7228 | 0.7255 |
| nn_w2v_cv_corpus | 0.7602 | 0.7647 |
| svm_tfidf_noneg | 0.6832 | 0.6863 |
| nn_tfidf_noneg | 0.604 | 0.6078 |

Total runtime: 2.6 min
