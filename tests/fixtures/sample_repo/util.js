import { readFile } from "fs";

export function greet(name) {
  return `hello ${name}`;
}

class Counter {
  constructor() {
    this.n = 0;
  }

  increment() {
    this.n += 1;
    return this.n;
  }
}

export const double = (x) => x * 2;
