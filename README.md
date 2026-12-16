# mnist-fann

digit recognition on mnist in c++ using [fann](https://github.com/libfann/fann). simple mlp 784-128-10, ~97.8% on the test set.

![predictions](docs/predictions_10x10.png)

first 100 test images, number in the corner = prediction, red = wrong (real label bottom right)

```
2                     4                     7

0 0 8 9 8 8 9 0 0     0 0 0 0 0 1 2 0 0     5 6 1 7 2 3 4 2 1
0 4 3 0 0 0 9 8 0     0 0 0 0 8 5 7 0 0     0 0 0 0 0 0 0 1 8
3 2 0 0 0 0 0 8 5     0 0 0 9 0 2 5 0 0     0 0 0 0 0 0 8 3 0
0 0 0 0 0 0 0 3 2     0 0 6 0 0 4 9 0 0     0 0 0 0 0 9 4 0 0
0 0 0 0 0 0 9 1 0     0 5 0 0 0 1 2 0 0     0 0 0 0 8 9 0 0 0
0 0 0 0 0 7 8 0 0     2 0 0 0 0 7 2 0 0     0 0 0 4 3 0 0 0 0
0 0 0 0 3 1 0 0 0     5 7 2 1 1 4 4 1 8     0 0 0 7 7 0 0 0 0
0 0 0 9 2 0 0 0 0     0 0 0 0 0 7 7 0 0     0 0 2 7 0 0 0 0 0
0 0 1 1 0 0 0 0 0     0 0 0 0 0 7 2 0 0     0 0 7 4 0 0 0 0 0
0 4 4 0 0 0 0 0 0     0 0 0 0 0 4 5 0 0     0 0 1 5 0 0 0 0 0
1 8 6 8 4 9 4 5 8     0 0 0 0 0 6 2 0 0     0 0 5 1 0 0 0 0 0
```

projekt realizowany w ramach przedmiotu podstawy informatyki 2024/2025 ITE
