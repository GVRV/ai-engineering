# Output

```
no mask accuracy: 0.42578125
with mask accuracy: 0.130859375
```

With mask accuracy is roughly "random", ~1/8 (vocab size is 8)
Without the mask, the accuracy is markedly higher.

# Notes

Upper triangle of weights after softmax is zero: yes
One sentence on why the mask exists: Without the causal mask, a model can achieve low training loss by attending to the token it is supposed to predict. That token exists in the training batch. It does not exist at generation time. The mask removes that path so the only way to get the loss down is to use information that will still be available when the model is producing one token at a time.

What I still find shaky, in full sentences:
- Nothing