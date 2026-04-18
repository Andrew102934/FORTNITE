# Fortnite Storm Circle Probability Simulator

This project analyzes Fortnite storm circle behavior and calculates the probability that a given landing location will be inside future circles. It uses image processing and geometric algorithms to simulate valid circle placements and visualize results directly on the map.

---

## Features

- Generate valid storm circles anywhere on the map  
- Supports multiple circle stages (early → late game)  
- Calculates probability of being inside the next circle  
- Visual heat-style overlays and circle simulations  
- Interactive controls for selecting landing points and circles  

---

## How It Works

The program processes a Fortnite map image and removes non-playable areas. It then generates valid storm circle centers based on map constraints.

For a selected landing point, the program:
- Simulates all valid circle placements (or samples if large)
- Checks whether the point lies inside each circle
- Computes probability based on valid outcomes

---

## How to Run

1. Install dependencies:


2. Run the program:


---

## Controls

- Click **LANDING** → select a landing point  
- Click **CIRCLE** → create or preview circles  
- `S` → save circle  
- `U` → undo  
- `R` → reset  
- `ESC` → return to menu  

---

## Screenshots

### 1. Basic Circle + Probability Calculation
![Circle Example](images/screenshot1.png)

This example shows a generated storm circle and a selected landing point (yellow). The program calculates the probability that this point will be inside the next circle based on all valid placements.

![alt text](image.png)

### 2. Multiple Circle Progression
![Multi Circle](images/screenshot2.png)

This demonstrates multiple storm circles (mid-game). The algorithm updates probabilities as circles shrink, showing how positioning becomes more restrictive over time.

![alt text](image-1.png)

### 3. Late Game Precision
![Late Game](images/screenshot3.png)

In later circles, the number of valid positions becomes very small. The program reflects this by showing lower probabilities and tighter circle constraints.

![alt text](image-2.png)

## Results

The program consistently shows that probability depends on both the landing location and the current circle size. Central positions tend to have higher survival probability, while edge positions are less reliable.

As circles get smaller, the number of valid placements decreases, and probabilities become more extreme (closer to 0 or 1). The results are stable across runs and align with expected Fortnite gameplay behavior.

---

## Technologies Used

- Python  
- OpenCV (image processing)  
- NumPy (numerical computation)  

---

## Notes

AI tools were used to assist with code generation, but all core logic, design decisions, and final implementation adjustments were developed and refined by the author.

---

## Future Improvements

- Add full heatmap visualization across entire map  
- Improve UI/UX for smoother interaction  
- Support real Fortnite map updates  
- Optimize performance for larger simulations  
