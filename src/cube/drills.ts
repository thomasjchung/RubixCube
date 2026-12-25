// Test drills: short known sequences done from a solved cube (and back to solved), recorded to
// measure and tune the camera tracker on a real camera, cube and lighting.

import { parseAlg } from "./model";

export interface Drill {
  name: string;
  /** what to do, from solved, white on the bottom and green in front */
  moves: string[];
  tip: string;
}

const rep = (alg: string, n: number) => Array.from({ length: n }, () => alg).join(" ");

export const DRILLS: Drill[] = [
  { name: "Every face", moves: parseAlg("R R' L L' U U' D D' F F' B B'"), tip: "Each face a quarter turn and back. Slowly, pausing after each turn." },
  { name: "U turns and y rotations", moves: parseAlg("U U2 U y y2 y U' U2 U' y' y2 y'"), tip: "Top-layer turns and whole-cube y rotations, white staying on the bottom." },
  { name: "Sexy move x6", moves: parseAlg(rep("R U R' U'", 6)), tip: "R U R' U' six times at your normal speed." },
  { name: "Sune x6", moves: parseAlg(rep("R U R' U R U2 R'", 6)), tip: "The Sune six times at your normal speed." },
  { name: "T-perm x2", moves: parseAlg(rep("R U R' U' R' F R2 U' R' U' R U R' F'", 2)), tip: "The T-perm twice at your normal speed." },
];
