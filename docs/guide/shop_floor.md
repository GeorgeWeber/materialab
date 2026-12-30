# Shop Floor: run the models without writing code

Shop Floor is a graphical interface for the package. It opens in your browser and does all
of its work on your own computer. After the [install](getting_started.md#install), start it
with

```bash
python -m materialite.shop_floor
```

![Shop Floor after a run of Hot Swap: the recipe, the grains and the result](images/shop_floor.png)

## Your first run

1. Pick the example **Laser tracks to grains**. It opens as a recipe, a list of steps on the
   left.
2. Press **Run**. It takes a few seconds and needs no graphics card.
3. Look at the grains in the middle. The sliders below cut the block open, and **Show**
   picks another field.
4. Change one part under **Hot Swap**, such as the solidification, and run again. Both runs
   stay in the list on the right.
5. Press **Script** to get the same recipe as a Python script. That is a good way to learn
   how the code works.

**Explain settings** says what each setting means. Two of the examples need an NVIDIA GPU
and CuPy.

Your runs are kept in the folder `shop-floor-runs` in your home folder. Ctrl+C in the
terminal ends the program.

## What to know

- The limits are those of the models behind it: see
  [Which model do I use?](which_model.md) A result that looks finished is not a checked one.
- Orange notes in the result are the warnings of the models. Read them before the picture.
- Pole figures are for cubic crystals. With few grains, chance alone makes strong peaks, so
  compare the highest peak with the number for random grains that is given beside it.
- Hot Swap shows how far it is, except with a fixed gradient. A thermal map of a part only
  shows the time it has taken.
- It answers only on your own computer, at an address with a key in it.
