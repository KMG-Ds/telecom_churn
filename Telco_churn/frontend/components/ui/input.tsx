import * as React from "react";
import { cn } from "@/lib/utils";

export function Input({ className, ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "h-10 w-full rounded-xl border border-border bg-zinc-900 px-3 text-sm outline-none ring-primary/30 focus:ring-2",
        className
      )}
      {...props}
    />
  );
}
