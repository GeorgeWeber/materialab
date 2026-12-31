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

Under **Add a step**, Hot Swap and the thermal map of a part come first among the **Process
models**. The [all-in-one laser models](which_model.md#all-in-one-laser-models) have a group of
their own. For a [keyhole](deep_end.md), set the share of the heat that goes down it. A flat
top, a ring or an ellipse as the beam is under **Advanced**.

**Explain settings** says what each setting means. Two of the examples need an NVIDIA GPU
and CuPy.

Your runs are kept in the folder `shop-floor-runs` in your home folder. Ctrl+C in the
terminal ends the program.

## What to know

- It runs the models of this package. [Which model do I use?](which_model.md) says what each
  one is for and which values to calibrate.
- Orange notes in the result are the warnings of the models.
- Pole figures are for cubic crystals. With few grains, chance alone makes peaks, so
  compare the highest peak with the number for random grains that is given beside it.
- Hot Swap shows how far it is, except with a fixed gradient. A thermal map of a part only
  shows the time it has taken.
- It answers only on your own computer, at an address with a key in it.
