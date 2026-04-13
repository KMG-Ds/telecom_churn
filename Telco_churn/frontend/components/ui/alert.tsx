import { cn } from "@/lib/utils";

export function Alert({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div className={cn("rounded-xl border border-border bg-zinc-900 p-3 text-sm", className)}>
      {children}
    </div>
  );
}
