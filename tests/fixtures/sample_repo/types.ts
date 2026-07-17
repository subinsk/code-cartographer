import { greet } from "./util";

export interface User {
  id: number;
  name: string;
}

export class Repo {
  private users: User[] = [];

  add(user: User): void {
    this.users.push(user);
  }

  find(id: number): User | undefined {
    return this.users.find((u) => u.id === id);
  }
}

export function welcome(user: User): string {
  return greet(user.name);
}
