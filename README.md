[![Quantum physics · A wave packet meets a finite barrier](cover.png)](https://oscartiz.github.io/#quantum-physics)

**[Watch the simulation](tunneling.gif)** · [Rust source](src/main.rs) · [Numerical method](GUIDE.md#implementation-notes) · [Full guide](GUIDE.md)

## Follow the wave packet

The peak starts on the left. When it reaches the barrier, the probability density splits. One part moves back to the left and the other continues to the right.

The barrier is **3 units wide** and **12 units high**. The packet’s mean energy is about **12.5**, so the animation includes components above the barrier.

## Run it locally

With stable Rust installed, run this in a fresh clone to regenerate the animation and the three plots.

```sh
cargo run --release
```

Open `tunneling.gif` to see all 150 frames. Compare the five lowest energy states in each potential below.

[Infinite well](infinite_square_well.png) · [Finite well](finite_square_well.png) · [Harmonic oscillator](harmonic_oscillator.png)
